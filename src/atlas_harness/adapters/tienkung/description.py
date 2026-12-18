"""Shared Pro joint, hand and asset conventions. No simulator imports."""
from __future__ import annotations

from copy import deepcopy
import math
from pathlib import Path
from typing import Mapping
from xml.etree import ElementTree as ET

from .controller import PRO_HAND_JOINTS, PRO_JOINTS, _check_names, _positions


class ProDescription:
    """Named limits and six independent hand commands per side, in URDF radians."""

    def __init__(self, urdf: str | Path):
        self.urdf = Path(urdf).expanduser().resolve()
        self._robot = ET.parse(self.urdf).getroot()
        joints = {j.attrib['name']: j for j in self._robot.findall('joint') if j.get('type') != 'fixed'}
        _check_names(joints, PRO_JOINTS, 'Pro URDF joints')
        self.limits = {}
        self.velocities = {}
        self.mimic = {}
        for name in PRO_JOINTS:
            joint = joints[name]
            limit = joint.find('limit').attrib
            self.limits[name] = tuple(float(limit[key]) for key in ('lower', 'upper', 'effort'))
            self.velocities[name] = float(limit['velocity'])
            follower = joint.find('mimic')
            if follower is not None:
                self.mimic[name] = (follower.attrib['joint'], float(follower.get('multiplier', 1)),
                                    float(follower.get('offset', 0)))
        self.active_hands = {}
        for side, names in PRO_HAND_JOINTS.items():
            active = tuple(n for n in names if n not in self.mimic)
            if len(active) != 6 or any(self.mimic[n][0] not in names[:i]
                                       for i, n in enumerate(names) if n in self.mimic):
                raise ValueError(f'unexpected {side} hand mimic chain')
            self.active_hands[side] = active
        if len(self.mimic) != 12:
            raise ValueError('expected exactly 12 Pro hand followers')

    def hand_targets(self, side: str, active: Mapping[str, float]) -> dict[str, float]:
        """Expand the two thumb axes and four finger axes, including the chained thumb."""
        _check_names(active, self.active_hands[side], f'{side} active hand joints')
        targets = _positions(active)
        for name in PRO_HAND_JOINTS[side]:
            if name in self.mimic:
                parent, scale, offset = self.mimic[name]
                targets[name] = targets[parent] * scale + offset
            lower, upper, _ = self.limits[name]
            if not lower <= targets[name] <= upper:
                raise ValueError(f'hand target outside joint limits: {name}')
        return targets

    def check_mimic(self, targets):
        for name, (parent, scale, offset) in self.mimic.items():
            if not math.isclose(targets[name], targets[parent] * scale + offset, abs_tol=1e-7):
                raise ValueError(f'inconsistent mimic target: {name}')

    def resolved_robot(self) -> ET.Element:
        """Resolve ROS package mesh references locally without writing in the donor."""
        robot = deepcopy(self._robot)
        for mesh in robot.iter('mesh'):
            path = self.urdf.parents[1] / 'meshes' / Path(mesh.attrib['filename']).name
            if not path.is_file():
                raise FileNotFoundError(path)
            mesh.set('filename', str(path))
        return robot
