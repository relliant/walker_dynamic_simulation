"""Task-local display options shared by MuJoCo viewers and offscreen cameras."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class MuJoCoRenderOptions:
    """An explicit geom-group mask, or unchanged MuJoCo defaults when omitted.

    Group numbers describe the composed task model, not a universal visual /
    collision convention.  Display filtering never changes physical contacts.
    """

    geom_groups: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.geom_groups is not None and (
            not isinstance(self.geom_groups, tuple) or len(self.geom_groups) != 6
            or any(type(value) not in (int, bool) or value not in (0, 1) for value in self.geom_groups)
        ):
            raise ValueError("geom_groups must be an immutable six-entry visibility mask")

    def apply(self, option) -> None:
        if self.geom_groups is not None:
            option.geomgroup[:] = self.geom_groups

    def make_scene_option(self, mj):
        option = mj.MjvOption()
        self.apply(option)
        return option
