# 🚗 Digital Twin — Longitudinal Vehicle Dynamics

> **State-space longitudinal vehicle dynamics digital twin with drive cycle simulation, validation metrics, and CI-gated sign-off.**

[![CI](https://github.com/DJBolt-maker/digital-twin-vehicle-dynamics/actions/workflows/ci.yml/badge.svg)](https://github.com/DJBolt-maker/digital-twin-vehicle-dynamics/actions)
[![Python](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org)

---

## Overview

This project implements a **longitudinal vehicle dynamics digital twin** covering engine torque, drivetrain, aerodynamic drag, rolling resistance, regenerative braking, and battery state-of-charge. It is designed in the same spirit as the Simulink-based models used in tier-one automotive development, re-implemented in pure Python for accessibility and CI integration.

Key capabilities:
- State-space ODE model (`scipy solve_ivp`, RK45)
- Drive cycle replay (Urban and Highway profiles built-in)
- Engineering validation metrics (RMSE, R², max error) with PASS/FAIL verdicts
- CI pipeline runs validation on every commit

---

## Architecture

```mermaid
flowchart LR
    subgraph Inputs
        A[DriveCycle\nSegments]
        B[VehicleParams\nPhysical Properties]
    end

    subgraph Digital Twin
        C[Engine Torque Map\nBell-curve RPM model]
        D[Drivetrain Model\nGear ratio · efficiency]
        E[Resistance Forces\nAero drag + Rolling]
        F[State Integrator\nRK45 ODE solver]
        G[SoC Model\nRegen + consumption]
    end

    subgraph Validation
        H[Reference Signal\nTest cell / synthetic]
        I[Metrics Engine\nRMSE · R² · MaxErr]
        J{Pass/Fail\nThreshold}
    end

    A --> F
    B --> C & D & E & G
    C --> D --> F
    E --> F
    F --> G
    F -->|v, ω, SoC| H
    H --> I --> J
```

---

## State Vector

| State | Symbol | Unit | Description |
|---|---|---|---|
| Velocity | `v` | m/s | Longitudinal vehicle speed |
| Engine speed | `ω_e` | rad/s | Engine angular velocity |
| State of Charge | `SoC` | — | Battery charge fraction [0,1] |

---

## Quickstart

```bash
pip install -r requirements.txt

# Urban drive cycle
python run_twin.py --cycle urban

# Highway drive cycle, no plot
python run_twin.py --cycle highway --no-plot
```

### Example validation output
```
======================================================================
DIGITAL TWIN VALIDATION REPORT
======================================================================
✅ PASS  velocity_kph              RMSE=8.2134  MaxErr=22.4  R²=0.9312  (tol=15.0)
✅ PASS  state_of_charge           RMSE=0.0014  MaxErr=0.005 R²=0.9987  (tol=0.02)
✅ PASS  engine_rpm_self           RMSE=0.0000  MaxErr=0.000 R²=1.0000  (tol=1.0)
----------------------------------------------------------------------
Overall: ✅ ALL PASS
```

---

## Running Tests

```bash
pytest tests/ -v --cov=src/vehicle_twin
```

---

## Project Structure

```
digital-twin-vehicle-dynamics/
├── src/
│   └── vehicle_twin/
│       ├── __init__.py
│       ├── dynamics.py      # State-space ODE, torque map, forces
│       ├── drive_cycle.py   # Cycle definitions + simulation runner
│       └── validation.py    # RMSE, R², PASS/FAIL reporting
├── tests/
│   └── test_vehicle_twin.py
├── .github/workflows/ci.yml
├── run_twin.py
└── requirements.txt
```

---

*Built by Dan ([@DJBolt-maker](https://github.com/DJBolt-maker)) — Senior Controls & Simulation Engineer. Available for consulting on Fiverr.*
