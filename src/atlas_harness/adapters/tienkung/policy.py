"""CPU TorchScript backend for the TienKung-Lab Lite sim2sim walk export."""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .controller import CONTROL_DT, _vector

# Lite serial order: left leg, right leg, left arm, right arm.
_DEFAULT_Q = np.array([0., -.5, 0., 1., -.5, 0.] * 2 + [0., .1, 0., -.3, 0., -.1, 0., -.3])
# Isaac policy order interleaves the limbs at each kinematic depth.
_TO_POLICY = np.array([0, 6, 12, 16, 1, 7, 13, 17, 2, 8, 14, 18, 3, 9, 15, 19, 4, 10, 5, 11])
_TO_SERIAL = np.argsort(_TO_POLICY)
_FRAME_SIZE = 75
_HISTORY_SIZE = 10 * _FRAME_SIZE


class TorchScriptWalk:
    """Load one explicitly selected, stateless 750 → 20 policy on construction."""

    def __init__(self, model: str | Path):
        import torch

        self._policy = torch.jit.load(str(Path(model).expanduser()), map_location="cpu").eval()
        self.reset()
        # Check the exported signature before the first command, without advancing history.
        self._infer(self._history)

    def reset(self) -> None:
        self._tick = 0
        self._history = np.zeros(_HISTORY_SIZE, dtype=np.float32)
        self._action = np.zeros(20)

    def _infer(self, history: np.ndarray) -> np.ndarray:
        import torch

        with torch.inference_mode():
            output = self._policy(torch.from_numpy(history))
            if not isinstance(output, torch.Tensor) or not output.is_floating_point():
                raise ValueError("expected a floating-point tensor from the walk policy")
            return _vector(output.numpy(), 20, "policy action")

    def step(self, q: np.ndarray, dq: np.ndarray, gravity: np.ndarray, gyro: np.ndarray,
             cmd: np.ndarray) -> np.ndarray:
        # sim2sim starts at zero phase on both legs and applies offsets after tick 0.
        phase = np.zeros(2) if self._tick == 0 else (self._tick * CONTROL_DT / .85 + np.array([.38, .88])) % 1.
        angle = 2 * np.pi * phase
        frame = np.concatenate((gyro, gravity, cmd, (q - _DEFAULT_Q)[_TO_POLICY], dq[_TO_POLICY],
                                self._action, np.sin(angle), np.cos(angle), [.38, .38]))
        if frame.shape != (_FRAME_SIZE,) or not np.isfinite(frame).all():
            raise ValueError("invalid walk observation")
        history = np.roll(self._history, -_FRAME_SIZE)
        history[-_FRAME_SIZE:] = np.clip(frame, -100., 100.)
        action = np.clip(self._infer(history), -100., 100.)
        # Commit only a successful step. Upper-body overrides never enter this buffer.
        self._history = history
        self._action = action
        self._tick += 1
        return _DEFAULT_Q + .25 * action[_TO_SERIAL]
