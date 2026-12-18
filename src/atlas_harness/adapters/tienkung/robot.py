"""Compatibility imports for scripts written before the Walker API."""
from ..walker.robot import ArmTarget, Walker

ProRobot = Walker
__all__ = ['ProRobot', 'ArmTarget']
