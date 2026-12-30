"""ThetaBench 1.1 • Multi-pathology diagnostic control with optimizer-state telemetry."""

from __future__ import annotations

from gymnasium.envs.registration import registry, register

__version__ = "1.1.0"

if "ThetaBench/Diagnose-v0" not in registry:
    register(id="ThetaBench/Diagnose-v0", entry_point="thetabench.v11.env:DiagnoseEnv")
