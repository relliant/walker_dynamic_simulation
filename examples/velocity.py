"""Drive the simulated Walker directly at 50 Hz. No viewer, hardware, or network."""
from tienkung_velocity import VelocityController

from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.tienkung import LITE_JOINTS, PRO_BODY_JOINTS
from atlas_harness.adapters.tienkung.scene13 import Scene13Simulation
from atlas_harness.adapters.walker import WalkerController, WalkerModel
from atlas_harness.app.walker import DRAWER, ROOT, WALKER_MODEL, WALKER_URDF


def main():
    robot = WalkerModel(WALKER_URDF)
    controller = WalkerController(VelocityController(str(WALKER_MODEL)))
    execution = SimExecution(Scene13Simulation(ROOT, DRAWER, robot))
    try:
        state = execution.begin_episode()
        controller.reset()
        initial = dict(zip(state.joint_names, state.joint_position, strict=True))
        # Hold head, waist and wrist joints. Let the gait choose shoulder/elbow swing.
        upper = {name: initial[name] for name in PRO_BODY_JOINTS if name not in LITE_JOINTS}
        hands = {side: robot.hand_targets(side, {n: initial[n] for n in names})
                 for side, names in robot.active_hands.items()}
        for ticks, vx in [(100, 0.), (100, -.15), (200, 0.)]:
            for _ in range(ticks):
                walk = controller.step(state, (vx, 0., 0.))
                execution.send_command(walk.compose(upper_body=upper, hands=hands))
                state = execution.read_state()
                if state.fell:
                    raise RuntimeError('Walker fell')
            print(f'{state.sim_time_s:.2f} s  vx={vx:+.2f}  {controller.backend.mode}  '
                  f'pelvis_xyz={state.root_position_w.round(4)}')
    finally:
        execution.close()


if __name__ == '__main__':
    main()
