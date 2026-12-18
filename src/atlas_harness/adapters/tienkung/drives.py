"""Position servo parameters shared by simulation backends."""

# Stiffness, damping, effort limit and velocity limit from TienKung-Lab's Lite USD config.
LITE_DRIVES = {
    'hip_roll': (700., 10., 180., 15.6), 'hip_pitch': (700., 10., 300., 15.6),
    'hip_yaw': (500., 5., 180., 15.6), 'knee_pitch': (700., 10., 300., 15.6),
    'ankle_pitch': (30., 2.5, 60., 12.8), 'ankle_roll': (16.8, 1.4, 30., 7.8),
    'shoulder_pitch': (60., 3., 52.5, 14.1), 'shoulder_roll': (20., 1.5, 52.5, 14.1),
    'shoulder_yaw': (10., 1., 52.5, 14.1), 'elbow_pitch': (10., 1., 52.5, 14.1),
}

# Simulation calibration, not hardware gains. The Pro has heavier distal links.
# Roll and elbow scale with nominal gravity torque, yaw with axial inertia.
_SWING_SCALE = {'shoulder_roll': 3.33, 'shoulder_yaw': 5., 'elbow_pitch': 5.5}


def pro_gains(name: str) -> tuple[float, float]:
    if name.startswith(('left_', 'right_')):
        return 5., .04
    if name.startswith(('body_', 'head_')):
        return 200., 20.
    axis = name.rsplit('_', 2)[0]
    if axis in ('elbow_yaw', 'wrist_pitch', 'wrist_roll'):
        return 80., 20.
    kp, kd = LITE_DRIVES[axis][:2]
    scale = _SWING_SCALE.get(axis, 1.)
    return kp * scale, kd * scale
