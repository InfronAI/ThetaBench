"""ThetaBench 0.8. Paired control of real classifier training."""

from gymnasium.envs.registration import register

__version__ = "0.8.0"
register(id="ThetaBench/Control-v0", entry_point="thetabench.v8.env:Control")
