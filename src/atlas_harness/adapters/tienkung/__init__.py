"""Simulation-only TienKung velocity control. No simulator or Torch import at startup."""
from .controller import (
    CONTROL_DT, LEG_JOINTS, LITE_JOINTS, PRO_BODY_JOINTS, PRO_HAND_JOINTS, PRO_JOINTS,
    SWING_JOINTS, TienKungController, VelocityBackend, WalkTargets,
)
from .policy import TorchScriptWalk

__all__ = [
    "CONTROL_DT", "LEG_JOINTS", "LITE_JOINTS", "PRO_BODY_JOINTS", "PRO_HAND_JOINTS",
    "PRO_JOINTS", "SWING_JOINTS", "TienKungController", "VelocityBackend", "WalkTargets",
    "TorchScriptWalk",
]
