"""
vehicle_twin/drive_cycle.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~~
Drive-cycle definitions and simulation runner.

Includes a built-in simplified Urban Drive Cycle (UDC) profile and
a runner that replays a drive cycle against the vehicle dynamics model.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import solve_ivp  # type: ignore

from .dynamics import VehicleParams, VehicleState, build_dynamics


@dataclass
class DriveCycleSegment:
    """A single constant-demand segment."""

    duration_s: float
    throttle: float       # [0, 1]
    brake_pressure: float  # [Pa]


def urban_drive_cycle() -> list[DriveCycleSegment]:
    """
    Simplified urban drive cycle with acceleration, cruise, and braking phases.
    Total duration: 195 seconds.
    """
    return [
        DriveCycleSegment(10.0, 0.0, 0.0),     # Idle
        DriveCycleSegment(20.0, 0.6, 0.0),     # Accelerate to ~50 kph
        DriveCycleSegment(30.0, 0.15, 0.0),    # Cruise
        DriveCycleSegment(15.0, 0.0, 0.3),     # Brake
        DriveCycleSegment(10.0, 0.0, 0.0),     # Idle at stop
        DriveCycleSegment(25.0, 0.75, 0.0),    # Accelerate harder
        DriveCycleSegment(40.0, 0.20, 0.0),    # Highway cruise
        DriveCycleSegment(15.0, 0.0, 0.5),     # Hard brake
        DriveCycleSegment(30.0, 0.0, 0.0),     # Idle / coast
    ]


def highway_drive_cycle() -> list[DriveCycleSegment]:
    """Simplified highway cycle — longer cruise at higher speed."""
    return [
        DriveCycleSegment(15.0, 0.0, 0.0),
        DriveCycleSegment(30.0, 0.80, 0.0),    # Ramp up to ~110 kph
        DriveCycleSegment(120.0, 0.25, 0.0),   # Highway cruise
        DriveCycleSegment(20.0, 0.0, 0.35),    # Exit decel
        DriveCycleSegment(15.0, 0.0, 0.0),
    ]


@dataclass
class SimulationResult:
    """Time-series output of a drive cycle simulation."""

    time_s: NDArray[np.float64]
    velocity_kph: NDArray[np.float64]
    engine_rpm: NDArray[np.float64]
    soc: NDArray[np.float64]
    throttle: NDArray[np.float64]
    brake_pressure: NDArray[np.float64]
    states: list[VehicleState] = field(default_factory=list)

    @property
    def distance_km(self) -> float:
        """Integrate velocity to get total distance [km]."""
        v_mps = self.velocity_kph / 3.6
        return float(np.trapz(v_mps, self.time_s) / 1000.0)

    @property
    def peak_velocity_kph(self) -> float:
        return float(self.velocity_kph.max())

    @property
    def soc_consumed(self) -> float:
        return float(self.soc[0] - self.soc[-1])


def run_drive_cycle(
    segments: list[DriveCycleSegment],
    params: VehicleParams | None = None,
    x0: NDArray[np.float64] | None = None,
    dt_out: float = 0.5,
) -> SimulationResult:
    """
    Simulate a vehicle over a sequence of drive cycle segments.

    Parameters
    ----------
    segments:
        List of DriveCycleSegment defining the drive profile.
    params:
        Vehicle parameters. Defaults to VehicleParams().
    x0:
        Initial state [v_mps, omega_e_rad_s, SoC]. Defaults to rest.
    dt_out:
        Output sample interval [s].

    Returns
    -------
    SimulationResult
    """
    if params is None:
        params = VehicleParams()
    if x0 is None:
        x0 = np.array([0.0, params.idle_omega_rad_s, 0.85])

    rhs = build_dynamics(params)

    all_t: list[float] = []
    all_x: list[NDArray[np.float64]] = []
    all_u: list[NDArray[np.float64]] = []

    t_current = 0.0
    x_current = x0.copy()

    for seg in segments:
        u = np.array([seg.throttle, seg.brake_pressure])
        t_end = t_current + seg.duration_s
        t_eval = np.arange(t_current, t_end, dt_out)

        sol = solve_ivp(
            lambda t, x: rhs(t, x, u),
            [t_current, t_end],
            x_current,
            method="RK45",
            t_eval=t_eval,
            rtol=1e-4,
            atol=1e-6,
        )

        # Clamp velocity >= 0 and SoC in [0,1]
        sol.y[0] = np.clip(sol.y[0], 0.0, None)
        sol.y[2] = np.clip(sol.y[2], 0.0, 1.0)

        for j in range(sol.y.shape[1]):
            all_t.append(sol.t[j])
            all_x.append(sol.y[:, j])
            all_u.append(u)

        x_current = sol.y[:, -1]
        t_current = t_end

    time_s = np.array(all_t)
    X = np.vstack(all_x)
    U = np.vstack(all_u)

    states = [
        VehicleState.from_arrays(all_t[i], all_x[i], all_u[i])
        for i in range(len(all_t))
    ]

    return SimulationResult(
        time_s=time_s,
        velocity_kph=X[:, 0] * 3.6,
        engine_rpm=X[:, 1] * 60.0 / (2.0 * np.pi),
        soc=X[:, 2],
        throttle=U[:, 0],
        brake_pressure=U[:, 1],
        states=states,
    )
