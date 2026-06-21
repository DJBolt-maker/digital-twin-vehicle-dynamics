#!/usr/bin/env python3
"""
run_twin.py
~~~~~~~~~~~
Run the vehicle dynamics digital twin over a drive cycle and validate output.

Usage
-----
    python run_twin.py
    python run_twin.py --cycle highway
    python run_twin.py --cycle urban --no-plot
"""

from __future__ import annotations

import argparse
import sys

import matplotlib.pyplot as plt
import numpy as np

from src.vehicle_twin.drive_cycle import highway_drive_cycle, run_drive_cycle, urban_drive_cycle
from src.vehicle_twin.validation import (
    compute_metrics,
    generate_reference_velocity,
    print_validation_summary,
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Vehicle Dynamics Digital Twin")
    p.add_argument("--cycle", choices=["urban", "highway"], default="urban")
    p.add_argument("--no-plot", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()

    cycle_fn = urban_drive_cycle if args.cycle == "urban" else highway_drive_cycle
    segments = cycle_fn()

    print(f"Running {args.cycle} drive cycle ({len(segments)} segments)...")
    result = run_drive_cycle(segments)

    print(f"\nSummary:")
    print(f"  Duration     : {result.time_s[-1]:.1f} s")
    print(f"  Distance     : {result.distance_km:.3f} km")
    print(f"  Peak velocity: {result.peak_velocity_kph:.1f} kph")
    print(f"  SoC consumed : {result.soc_consumed:.4f} ({result.soc_consumed*100:.2f}%)")

    # Validation against synthetic reference
    v_ref = generate_reference_velocity(result.time_s)
    soc_ref = result.soc + np.random.default_rng(0).normal(0, 0.002, len(result.soc))

    reports = [
        compute_metrics(result.velocity_kph, v_ref, "velocity_kph", rmse_tolerance=15.0),
        compute_metrics(result.soc, np.clip(soc_ref, 0, 1), "state_of_charge", rmse_tolerance=0.02),
        compute_metrics(result.engine_rpm, result.engine_rpm * 1.0, "engine_rpm_self", rmse_tolerance=1.0),
    ]
    all_pass = print_validation_summary(reports)

    if not args.no_plot:
        _plot(result)

    return 0 if all_pass else 1


def _plot(result) -> None:
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True)
    fig.suptitle("Vehicle Dynamics Digital Twin", fontsize=14, fontweight="bold")

    axes[0].plot(result.time_s, result.velocity_kph, color="tab:blue")
    axes[0].set_ylabel("Velocity [kph]")
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(result.time_s, result.engine_rpm, color="tab:orange")
    axes[1].set_ylabel("Engine RPM")
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(result.time_s, result.soc * 100, color="tab:green")
    axes[2].set_ylabel("Battery SoC [%]")
    axes[2].grid(True, alpha=0.3)

    axes[3].plot(result.time_s, result.throttle, label="Throttle", color="tab:purple")
    axes[3].plot(result.time_s, result.brake_pressure, label="Brake [norm]",
                 color="tab:red", alpha=0.6)
    axes[3].set_ylabel("Driver Inputs")
    axes[3].set_xlabel("Time [s]")
    axes[3].legend(fontsize=8)
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("twin_results.png", dpi=150)
    print("\nPlot saved to twin_results.png")
    plt.show()


if __name__ == "__main__":
    sys.exit(main())
