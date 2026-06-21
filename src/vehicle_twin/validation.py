"""
vehicle_twin/validation.py
~~~~~~~~~~~~~~~~~~~~~~~~~~~
Validation utilities: compare digital twin output against reference data
and compute standard engineering metrics used in SIL/HIL sign-off.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from numpy.typing import NDArray


@dataclass
class ValidationReport:
    """Structured output of a twin vs. reference comparison."""

    metric_name: str
    rmse: float
    max_error: float
    mean_abs_error: float
    r_squared: float
    passed: bool
    tolerance: float

    def __str__(self) -> str:
        status = "✅ PASS" if self.passed else "❌ FAIL"
        return (
            f"{status}  {self.metric_name:<25} "
            f"RMSE={self.rmse:.4f}  MaxErr={self.max_error:.4f}  "
            f"R²={self.r_squared:.4f}  (tol={self.tolerance})"
        )


def compute_metrics(
    predicted: NDArray[np.float64],
    reference: NDArray[np.float64],
    metric_name: str = "signal",
    rmse_tolerance: float = 5.0,
) -> ValidationReport:
    """
    Compare predicted vs. reference arrays and compute validation metrics.

    Parameters
    ----------
    predicted:
        Twin output.
    reference:
        Ground-truth or reference signal (same length).
    metric_name:
        Label for the report.
    rmse_tolerance:
        Maximum allowable RMSE for PASS verdict.
    """
    if len(predicted) != len(reference):
        # Interpolate to common length
        x_pred = np.linspace(0, 1, len(predicted))
        x_ref = np.linspace(0, 1, len(reference))
        reference = np.interp(x_pred, x_ref, reference)

    residuals = predicted - reference
    rmse = float(np.sqrt(np.mean(residuals**2)))
    max_err = float(np.abs(residuals).max())
    mae = float(np.abs(residuals).mean())

    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((reference - reference.mean()) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else 1.0

    return ValidationReport(
        metric_name=metric_name,
        rmse=rmse,
        max_error=max_err,
        mean_abs_error=mae,
        r_squared=r2,
        passed=rmse <= rmse_tolerance,
        tolerance=rmse_tolerance,
    )


def generate_reference_velocity(time_s: NDArray[np.float64]) -> NDArray[np.float64]:
    """
    Generate a synthetic reference velocity profile for validation demonstration.

    In a real project this would load measured test-cell data from CSV/MDF.
    Here we add realistic noise and a calibration offset to a known profile.
    """
    rng = np.random.default_rng(seed=42)
    # Smooth reference: trapezoidal profile
    ref = np.zeros_like(time_s)
    t_max = time_s[-1]
    for i, t in enumerate(time_s):
        if t < t_max * 0.2:
            ref[i] = (t / (t_max * 0.2)) * 100.0      # Ramp up
        elif t < t_max * 0.7:
            ref[i] = 100.0                              # Cruise
        else:
            ref[i] = max(0.0, 100.0 * (1.0 - (t - t_max * 0.7) / (t_max * 0.3)))
    # Add sensor noise
    ref += rng.normal(0, 1.5, size=len(time_s))
    return np.clip(ref, 0.0, None)


def print_validation_summary(reports: list[ValidationReport]) -> bool:
    """Print a formatted validation summary. Returns True if all passed."""
    print("\n" + "=" * 70)
    print("DIGITAL TWIN VALIDATION REPORT")
    print("=" * 70)
    for r in reports:
        print(r)
    print("-" * 70)
    all_pass = all(r.passed for r in reports)
    print(f"Overall: {'✅ ALL PASS' if all_pass else '❌ FAILURES DETECTED'}")
    print("=" * 70)
    return all_pass
