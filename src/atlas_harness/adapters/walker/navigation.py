"""Planar feedback for Walker's free-root simulation and 50 Hz native gait."""
from collections import deque
import math

import numpy as np

from atlas_harness.core.geometry import quaternion_yaw
from ..tienkung.controller import CONTROL_DT

# Native takeoff rephases the gait. Two 0.85 s strides repeat after 85 commands.
PERIOD = 85
DOCK_PHASE = 52


def wrap(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


def rotation(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


def pose(state):
    return np.array([*state.root_position_w[:2], quaternion_yaw(state.root_quaternion_wxyz)])


def world_goal(start, displacement):
    return np.array([*(start[:2] + rotation(start[2]) @ displacement[:2]), wrap(start[2] + displacement[2])])


def stop_reference(goal):
    # Measured motion from steady stepping through native zero, stance and
    # wrist recovery at DOCK_PHASE. Calibrated for this unloaded MuJoCo model.
    return world_goal(goal, (-.081, -.019, -.002))


class GaitFeedback:
    """One motion, starting at takeoff. Only the caller advances simulation time."""

    def __init__(self, reference):
        self.reference = reference
        self.history = deque(maxlen=43)
        self.previous_ready = False
        self.gait_tick = 0

    def observe(self, state, mode):
        # Low cruise requests can enter the native velocity dead zone for a
        # whole step. Only a return to stance rephases the next takeoff.
        if mode in ('standing', 'settling'):
            self.gait_tick = 0
            self.previous_ready = False
        else:
            self.gait_tick += 1
        x, y, yaw = pose(state)
        yaw = wrap(yaw - self.reference[2])
        if self.history:
            last = self.history[-1][2]
            yaw = last + wrap(yaw - last)
        self.history.append((x, y, yaw, *state.root_linear_velocity_w[:2]))
        # Remove fore-aft ripple over half a stride, lateral sway over a full
        # stride. Advance each mean by its filter delay using measured velocity.
        samples = np.asarray(self.history)
        short, full = samples[-21:].mean(axis=0), samples.mean(axis=0)
        self.heading = wrap(-short[2])
        self.turning = abs(self.heading) > .35
        axes = rotation(self.reference[2] - self.heading if self.turning else self.reference[2])
        self.vx = short[3:] @ axes[:, 0]
        self.vy = full[3:] @ axes[:, 1]
        self.dx = (self.reference[:2] - short[:2]) @ axes[:, 0] - .20 * self.vx
        self.dy = (self.reference[:2] - full[:2]) @ axes[:, 1] - .42 * self.vy

    def command(self, desired, lateral, yaw):
        # Feedforward offsets cancel the Lite policy's measured drift on Walker.
        return np.clip([1.25 * desired - .07 - .82 * self.vx,
                        1.7 * lateral - .035 - .5 * self.vy, 1.4 * yaw - .03],
                       [-.30, -.15, -.30], [.30, .15, .30])

    def cruise(self, tick, speed):
        # Follow a moving longitudinal reference after the start-up weight shift.
        lag = speed * (tick * CONTROL_DT - .65) + self.dx
        command = self.command(min(.30, speed + .6 * lag), self.dy, self.heading)
        if tick < 54:
            command[0] = min(.30, .21 + .6 * speed)
        return command

    def approach(self, tick, speed):
        if self.turning:
            return self.command(0., 0., self.heading)
        command = self.command(np.clip(.70 * self.dx, -.14, speed), self.dy, self.heading)
        if tick == 0 and max(abs(command)) < .06:
            command[0] = .06  # Cross the native gait's 0.05 takeoff threshold.
        return command

    def aligned(self):
        if self.gait_tick < 200 or self.gait_tick % PERIOD != DOCK_PHASE:
            return False
        # Require convergence at two matching phases to reject moving crossings.
        ready = (abs(self.dx + .008) < .012 and abs(self.dy) < .012
                 and abs(self.heading) < .016 and abs(self.vx) < .045)
        settled = self.previous_ready and ready
        self.previous_ready = ready
        return settled

    def decelerate(self, *, timeout=False):
        if not self.gait_tick or (self.gait_tick % PERIOD in (9, DOCK_PHASE)
                                  and abs(self.vx) < .04 and abs(self.vy) < .05):
            return None
        # On timeout abandon the goal, including lateral and yaw pursuit.
        return self.command(0., 0. if timeout else self.dy, 0. if timeout else self.heading)
