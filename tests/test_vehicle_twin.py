"""Tests for digital twin vehicle dynamics."""

from __future__ import annotations

import numpy as np
import pytest

from src.vehicle_twin.dynamics import (
    VehicleParams,
    VehicleState,
    aero_drag,
    build_dynamics,
    engine_torque_map,
    rolling_resistance,
)
from src.vehicle_twin.drive_cycle import (
    DriveCycleSegment,
    highway_drive_cycle,
    run_drive_cycle,
    urban_drive_cycle,
)
from src.vehicle_twin.validation import (
    ValidationReport,
    compute_metrics,
    generate_reference_velocity,
)


class TestDynamics:

    def test_engine_torque_zero_at_zero_throttle(self):
        p = VehicleParams()
        assert engine_torque_map(300.0, 0.0, p) == pytest.approx(0.0)

    def test_engine_torque_positive_at_full_throttle(self):
        p = VehicleParams()
        t = engine_torque_map(300.0, 1.0, p)
        assert t > 0.0
        assert t <= p.max_torque_nm

    def test_aero_drag_increases_with_speed(self):
        p = VehicleParams()
        assert aero_drag(30.0, p) > aero_drag(10.0, p)

    def test_rolling_resistance_zero_when_stopped(self):
        p = VehicleParams()
        assert rolling_resistance(0.0, p) == pytest.approx(0.0)

    def test_rhs_returns_correct_shape(self):
        p = VehicleParams()
        rhs = build_dynamics(p)
        x0 = np.array([10.0, 300.0, 0.8])
        u = np.array([0.5, 0.0])
        dxdt = rhs(0.0, x0, u)
        assert dxdt.shape == (3,)

    def test_vehicle_accelerates_with_throttle(self):
        p = VehicleParams()
        rhs = build_dynamics(p)
        x = np.array([0.0, p.idle_omega_rad_s, 0.8])
        u = np.array([0.8, 0.0])
        dxdt = rhs(0.0, x, u)
        assert dxdt[0] > 0.0  # Positive acceleration

    def test_vehicle_decelerates_with_brake(self):
        p = VehicleParams()
        rhs = build_dynamics(p)
        x = np.array([20.0, 300.0, 0.8])
        u = np.array([0.0, 0.8])
        dxdt = rhs(0.0, x, u)
        assert dxdt[0] < 0.0  # Negative acceleration


class TestDriveCycle:

    def test_urban_cycle_has_segments(self):
        cycle = urban_drive_cycle()
        assert len(cycle) > 0

    def test_simulation_runs_urban(self):
        result = run_drive_cycle(urban_drive_cycle())
        assert len(result.time_s) > 0
        assert result.velocity_kph.min() >= 0.0

    def test_simulation_runs_highway(self):
        result = run_drive_cycle(highway_drive_cycle())
        assert result.peak_velocity_kph > 50.0

    def test_soc_decreases_over_cycle(self):
        result = run_drive_cycle(urban_drive_cycle())
        # SoC should generally decrease (energy consumed)
        assert result.soc[-1] <= result.soc[0] + 0.01  # small tolerance for regen

    def test_distance_positive(self):
        result = run_drive_cycle(urban_drive_cycle())
        assert result.distance_km > 0.0

    def test_vehicle_state_from_arrays(self):
        x = np.array([27.78, 300.0, 0.75])
        u = np.array([0.3, 0.0])
        state = VehicleState.from_arrays(10.0, x, u)
        assert state.velocity_kph == pytest.approx(27.78 * 3.6, rel=1e-4)


class TestValidation:

    def test_identical_signals_perfect_r2(self):
        sig = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        report = compute_metrics(sig, sig.copy(), rmse_tolerance=1.0)
        assert report.r_squared == pytest.approx(1.0, abs=1e-6)
        assert report.rmse == pytest.approx(0.0, abs=1e-6)
        assert report.passed

    def test_large_error_fails(self):
        ref = np.ones(50) * 100.0
        pred = np.ones(50) * 150.0
        report = compute_metrics(pred, ref, rmse_tolerance=5.0)
        assert not report.passed

    def test_reference_velocity_generation(self):
        t = np.linspace(0, 200, 400)
        v_ref = generate_reference_velocity(t)
        assert v_ref.shape == t.shape
        assert v_ref.min() >= 0.0
