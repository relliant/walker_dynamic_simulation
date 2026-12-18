"""Dependency-light structural ports for core orchestration.

The composition root owns concrete adapters.  Core code only emits requests and
accepts observations; these protocols neither step physics nor perform I/O.
"""
from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from .execution import CapturePacket, ControlCommand, RobotStateSample


@runtime_checkable
class ExecutionPort(Protocol):
    """One execution backend; latest_capture must never wait for a new frame."""

    def begin_episode(self) -> RobotStateSample: ...
    def read_state(self) -> RobotStateSample: ...
    def send_command(self, command: ControlCommand) -> float | None:
        """Return the post-send observation-clock time for asynchronous feedback."""
        ...
    def latest_capture(self, *, episode_id: int, spec_version: int) -> CapturePacket | None: ...
    def joint_limits(self, names: Sequence[str]) -> Any: ...
    def close(self) -> None: ...


@runtime_checkable
class GroundingPort(Protocol):
    def request_grounding(self, entity: str, phrase: str, *, spec_version: int) -> None: ...


@runtime_checkable
class NavigationPort(Protocol):
    def request_navigation(self, objective: str, *, carry: bool) -> None: ...


@runtime_checkable
class ReferencePort(Protocol):
    def request_reference(self, stage: str, *, preserve_offset: bool = True) -> None: ...


@runtime_checkable
class HandPort(Protocol):
    def request_hand_stage(self, stage: str) -> None: ...


@runtime_checkable
class ObservationPort(Protocol):
    def request_observation(self, reason: str, entities: Sequence[str]) -> None: ...


@runtime_checkable
class ModelClient(Protocol):
    """Provider-neutral client implemented by the application adapter."""

    def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: Sequence[Mapping[str, Any]],
        *,
        cancel: Any | None = None,
        public_event: Any | None = None,
    ) -> Any: ...
