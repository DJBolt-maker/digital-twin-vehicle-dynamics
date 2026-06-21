"""
vehicle_twin/dynamics.py
~~~~~~~~~~~~~~~~~~~~~~~~~
Longitudinal vehicle dynamics digital twin.

State vector: x = [v, omega_e, SoC]
  v       — vehicle velocity [m/s]
  omega_e — engine angular speed [rad/s]
  SoC     — battery state of charge [0, 1]

Inputs: u = [throttle, brake_pressure]
  throttle        — normalised [0, 1]
  brake_pressure  — [Pa]
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass
class VehicleParams:
    """Physical parameters for the longitudinal vehicle model."""

    # Vehicle
    mass_kg: float = 1800.0         # Total vehicle mass [kg]
    cd: float = 0.30                 # Aerodynamic drag coefficient
    frontal_area_m2: float = 2.2    # Frontal area [m²]
    rho_air: float = 1.225           # Air density [kg/m³]
    crr: float = 0.012               # Rolling resistance coefficient
    g: float = 9.81                  # Gravity [m/s²]

    # Drivetrain
    wheel_radius_m: float = 0.32
    gear_ratio: float = 8.5          # Combined final drive ratio
    drivetrain_efficiency: float = 0.92

    # Engine
    max_torque_nm: float = 320.0     # Peak engine torque [N·m]
    idle_omega_rad_s: float = 83.8   # ~800 RPM [rad/s]
    max_omega_rad_s: float = 628.3   # ~6000 RPM [rad/s]
    engine_inertia_kg_m2: float = 0.25

    # Battery / hybrid
    battery_capacity_wh: float = 5000.0
    regen_efficiency: float = 0.70

    # Brakes
    brake_torque_gain: float = 1800.0  # [N·m / Pa] (simplified)


def engine_torque_map(omega: float, throttle: float, params: VehicleParams) -> float:
    """
    Simple engine torque map: peak torque × throttle × bell-curve vs RPM.

    A real map would be a 2D lookup table from dyno data; this captures
    the shape without proprietary data.
    """
    omega_norm = np.clip(omega / params.max_omega_rad_s, 0.0, 1.0)
    # Bell-curve efficiency: peaks around 60% of max RPM
    rpm_factor = np.exp(-((omega_norm - 0.6) ** 2) / 0.08)
    return float(params.max_torque_nm * throttle * rpm_factor)


def aero_drag(v: float, params: VehicleParams) -> float:
    """Aerodynamic drag force [N]."""
    return 0.5 * params.rho_air * params.cd * params.frontal_area_m2 * v**2


def rolling_resistance(v: float, params: VehicleParams) -> float:
    """Rolling resistance force [N] (zero when stopped)."""
    return params.crr * params.mass_kg * params.g * np.sign(v) if abs(v) > 0.01 else 0.0


def build_dynamics(
    params: VehicleParams,
) -> "callable[[float, NDArray[np.float64], NDArray[np.float64]], NDArray[np.float64]]":
    """
    Return ODE RHS for longitudinal vehicle dynamics.

    Parameters
    ----------
    params:
        VehicleParams instance.

    Returns
    -------
    Callable
        rhs(t, x, u) -> dx/dt,  where x = [v, omega_e, SoC], u = [throttle, brake]
    """
    p = params

    def rhs(
        t: float,
        x: NDArray[np.float64],
        u: NDArray[np.float64],
    ) -> NDArray[np.float64]:
        v, omega_e, soc = x
        throttle = float(np.clip(u[0], 0.0, 1.0))
        brake_p = float(np.clip(u[1], 0.0, 1e6))

        # Engine torque and traction force
        t_eng = engine_torque_map(omega_e, throttle, p)
        f_traction = (t_eng * p.gear_ratio * p.drivetrain_efficiency) / p.wheel_radius_m

        # Braking force (split: friction + regen)
        f_brake = (brake_p * p.brake_torque_gain) / p.wheel_radius_m
        f_regen = min(f_brake * 0.3, 5000.0)   # Simplified regen split
        f_friction_brake = f_brake - f_regen

        # Resistance forces
        f_drag = aero_drag(v, p)
        f_roll = rolling_resistance(v, p)

        # Net longitudinal force
        f_net = f_traction - f_drag - f_roll - f_friction_brake

        # dv/dt
        dv_dt = f_net / p.mass_kg

        # Engine speed tracks wheel speed through gear ratio
        omega_wheel = max(v, 0.0) / p.wheel_radius_m
        omega_e_desired = omega_wheel * p.gear_ratio + p.idle_omega_rad_s
        omega_e_desired = np.clip(omega_e_desired, p.idle_omega_rad_s, p.max_omega_rad_s)
        domega_dt = (omega_e_desired - omega_e) / 0.1   # First-order lag

        # Battery SoC
        p_regen_w = f_regen * max(v, 0.0) * p.regen_efficiency
        p_engine_w = t_eng * omega_e
        p_net_w = p_regen_w - p_engine_w * 0.05   # Hybrid: 5% electrical assist
        dsoc_dt = p_net_w / (p.battery_capacity_wh * 3600.0)

        return np.array([dv_dt, domega_dt, dsoc_dt])

    return rhs


@dataclass
class VehicleState:
    """Snapshot of vehicle state at a given time."""

    time_s: float
    velocity_mps: float
    velocity_kph: float
    engine_rpm: float
    soc: float
    throttle: float
    brake_pressure: float

    @classmethod
    def from_arrays(
        cls,
        t: float,
        x: NDArray[np.float64],
        u: NDArray[np.float64],
    ) -> "VehicleState":
        v, omega_e, soc = x
        return cls(
            time_s=t,
            velocity_mps=float(v),
            velocity_kph=float(v * 3.6),
            engine_rpm=float(omega_e * 60 / (2 * np.pi)),
            soc=float(np.clip(soc, 0.0, 1.0)),
            throttle=float(u[0]),
            brake_pressure=float(u[1]),
        )
