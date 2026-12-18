"""Public Walker simulation API. Load simulator dependencies only when requested."""
from ..tienkung.controller import CONTROL_DT, TienKungController as WalkerController

__all__ = ['Walker', 'WalkerController', 'WalkerSimulation', 'WalkerModel', 'GroundingDino',
           'QwenVision', 'ArmTarget', 'tcp_pose', 'CONTROL_DT']


def __getattr__(name):
    if name == 'QwenVision':
        from .qwen import QwenVision
        return QwenVision
    if name == 'GroundingDino':
        from .grounding import GroundingDino
        return GroundingDino
    if name in ('WalkerSimulation', 'WalkerModel'):
        from ..tienkung.pro import ProModel, ProSimulation
        return ProSimulation if name == 'WalkerSimulation' else ProModel
    if name in ('Walker', 'ArmTarget', 'tcp_pose'):
        from . import robot
        return getattr(robot, name)
    raise AttributeError(name)
