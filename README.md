# Walker Dynamic Simulation

在 MuJoCo 中控制带双手的 Walker（天工 Pro）：从速度指令、停靠、RGB-D 避障，到双臂操作 LocoManiLab Scene13 厨房的抽屉、冰箱和烤箱。**首次上手建议运行开抽屉演示**：它用头部相机定位把手，在同一段动态仿真中靠位、勾拉、松手、收臂、退离并站稳。无需模型服务、CUDA、ROS、Isaac Sim 或真机。

这是独立的 Walker 仿真适配，不是 LocoManiLab 官方完整评测器。保留 `atlas walker` 命令和 `atlas_harness` Python 导入名，使用独立虚拟环境，不要与其他同名包混装。

## 1. 换一台机器安装

支持 **Linux x86_64，Python 3.11**。Ubuntu 22.04 / 24.04 上准备 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和以下系统包。`uv` 会在需要时安装 Python，不需要自己创建 Conda 环境。

```bash
sudo apt-get update
sudo apt-get install -y git ca-certificates g++ libeigen3-dev libgl1 libegl1 libegl-mesa0 libgl1-mesa-dri libosmesa6

git clone https://github.com/relliant/walker_dynamic_simulation.git
cd walker_dynamic_simulation
uv sync --locked
.venv/bin/python -I tools/prepare.py
uv pip check
```

看到 `Native controller and ONNX inference OK` 和 `Scene13: verified 1526 files` 后即可运行。机器人 URDF、63 个 STL、C++ 控制器和 ONNX 步行权重已在仓库内，不需要 Git LFS、私有仓库、预编译的部署目录或系统级 ONNX Runtime。不要复制其他机器的 `.venv`，在新克隆中重新执行安装命令。

首次安装需要访问 PyPI、GitHub（含 Releases）。准备脚本下载校验过的 ONNX Runtime CPU 1.16.3，编译 Python 绑定，再从[固定的公开资源快照](https://github.com/relliant/agentic_robotics/tree/44e963d72fc86ebc27993a45964c9279ca87cc45/assets/locomanilab/scene13)稀疏检出厨房数据。只安装清单内的文件，不安装或导入原项目。场景不随本仓库重新分发，使用前请查看[依赖来源与许可](THIRD_PARTY.md)。完成后下面的离线示例不访问网络。

## 2. 第一次仿真

在仓库根目录执行。无窗口运行时指定 EGL；没有显示器也能输出头部图像。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
MUJOCO_GL=egl .venv/bin/atlas walker --demo drawer --capture-dir captures/drawer
```

每个阶段打印一行 JSON。以最后一行的 `phase=evaluation`、`geometry_success=true` 和 `standing=true` 确认抽屉达标且机器人站稳。场景按关节开度和持续时间评分；拉动时的 `reached` 只描述末端跟踪精度，不是任务评分。`--capture-dir` 必须是新目录，输出末帧 `rgb.png` 和 `depth.npz`（米制光轴深度、内参、相机位姿、仿真时间）。重复运行时换目录或省略该选项。

有桌面时直接打开交互窗口，**不要同时设置** `MUJOCO_GL=egl`：

```bash
.venv/bin/atlas walker --demo drawer --viewer
```

每条命令都启动一个独立回合。只运行 `--task` 会让机器人站立观察，不会自动开门。三个任务共用原场景和家具关节，各自读取原始出生位姿与开度规格。

| `--task` | 初始开度 | 场景达标条件 |
|---|---:|---|
| `locomanilab_open_drawer_scene13` | 20% | ≥ 80% 保持 1 秒 |
| `locomanilab_open_fridge_scene13` | 10% | ≥ 50% 保持 1 秒 |
| `locomanilab_open_oven_scene13` | 10% | ≥ 50% 保持 1 秒 |

## 3. 行走、停靠与避障

```bash
# 厨房出生点靠近家具，先向后行走 2 秒，停车后再观察 1 秒
.venv/bin/atlas walker --task locomanilab_open_fridge_scene13 --velocity -.15 0 0 --seconds 2 --zero-seconds 1

# 不指定任务时使用独立平地。前进、相对停靠、绕开实体箱体到达前方 4 米
.venv/bin/atlas walker --velocity .30 0 0 --seconds 5
.venv/bin/atlas walker --dock .80 -.14 -.20
MUJOCO_GL=egl .venv/bin/atlas walker --demo navigation
.venv/bin/atlas walker --help
```

- `--velocity VX VY WZ`：机体系前、左、逆时针为正，单位 m/s、m/s、rad/s；上限 ±0.30、±0.15、±0.30。非零运动至少 0.30 秒，按 0.02 秒递增；只有纯前进支持超过 3 秒。准备和制动另计。
- `--dock DX DY DYAW` 用起始骨盆坐标系，`--dock-world X Y YAW` 用世界系。速度控制与停靠均不避障。
- `--navigate` / `--navigate-world` 从头部深度图估计地面和静态障碍。以 `reached` 和 `standing` 判断结果。没有 SLAM，使用模拟器提供的机器人自身位姿，不能保证盲区安全。

## 4. 接入 Python 与底层控制

运行 [50 Hz 速度控制示例](examples/velocity.py)，直接向原生后端提供观测和速度，在厨房执行站立、后退、回零：

```bash
.venv/bin/python -I examples/velocity.py
```

每台机器人独立创建 `VelocityController`。每个回合仅在开始时 `reset()`。每 20 ms 调用一次 `WalkerController.step(state, (vx, vy, wz))`，得到 **12 个腿部绝对关节角和 8 个肩肘摆臂建议**。`compose()` 补齐头腰、腕臂及双手；每手 6 个主动关节按 URDF 展开为 12 个关节目标。`SimExecution.send_command()` 一次执行 20 个 1 ms 子步。不要自行再调用 `mj_step`，也不要在同一回合混用裸控制循环和高层控制。原生 `standing` 模式不等于实测已站稳。

高层接口适合在同一回合内顺序操作。下面示例用 `.venv/bin/python` 运行，无桌面时先设置 `MUJOCO_GL=egl`：

```python
from tienkung_velocity import VelocityController
from atlas_harness.adapters.sim_execution import SimExecution
from atlas_harness.adapters.tienkung.scene13 import Scene13Simulation
from atlas_harness.adapters.walker import Walker, WalkerController, WalkerModel
from atlas_harness.app.walker import DRAWER, ROOT, WALKER_MODEL, WALKER_URDF

robot = WalkerModel(WALKER_URDF)
sim = Scene13Simulation(ROOT, DRAWER, robot)
execution = SimExecution(sim)
try:
    walker = Walker(execution, WalkerController(VelocityController(str(WALKER_MODEL))), robot)
    walker.begin_episode()
    print(walker.dock(by=(-.20, -.18, 0.)))
    walker.posture(head=(0., .4, 0.))
    frame = walker.look()
    print(frame.timestamp, frame.rgb.shape, frame.depth.shape)
    print(walker.goto('left', by=(.04, 0., .03), dry_run=True))
    walker.gripper('left', .7)
    walker.home()
    print(walker.standing, sim.evaluate_task_geometry())
finally:
    execution.close()
```

`look()` 读取当前时刻，不额外步进。`goto` / `reach` 支持单臂、双臂和直线轨迹；世界坐标用米、姿态用 wxyz。`dry_run=True` 只预检运动学，不能证明接触后可达。`gripper` 的 0 为闭合，1 为张开。行走前用 `home()` 归还手臂并恢复头腰。完整操作见[抽屉演示](src/atlas_harness/app/walker_drawer.py)和 [Walker 接口](src/atlas_harness/adapters/walker/robot.py)。

## 5. 可选：视觉和模型决策

以下功能**不是快速上手的前置条件**。本仓库不含任何服务地址、凭据、检测器或大语言模型权重。

- `--instruct '任务描述'`、`--demo decision`、`--demo manipulation` 默认使用 Responses 兼容服务。仅在允许外发任务、头部 RGB 和动作反馈时使用，先自行导出 `BASE_URL`、`API_KEY`、`API_MODEL`。不读取 `.env`，不自动切换服务。模型报告与 `scene_evaluation` 分开；`--demo manipulation` 另要求场景评分通过、收臂和站稳。
- `--local-vlm DIR` 显式改用本地 Qwen3.5 视觉模型。`--demo language --detector DIR` 或 `--navigate-to '走到最远的橙色箱子前面' --detector DIR` 用本地 Grounding DINO。模型目录需完整且可信。按平台另装匹配的 PyTorch / torchvision、`transformers==5.5.0`，本地 VLM 另需 `accelerate==1.16.0`，CUDA NF4 另需 `bitsandbytes==0.49.2`。可选栈不在基础锁文件内。

## 故障排查与测试

- 缺少 `tienkung_velocity`：在本克隆内完成 `uv sync --locked` 后重新执行 `.venv/bin/python -I tools/prepare.py --flat-only`。只体验平地也可先用此选项，随后用 `--scene-only` 补齐厨房。
- 资源下载受限：已有可信副本时使用 `.venv/bin/python -I tools/prepare.py --ort-archive /path/to/onnxruntime-linux-x64-1.16.3.tgz --scene-source /path/to/scene13`。清单与哈希检查相同。已有场景校验失败时先移走并保留旧目录，再执行 `--scene-only`，不会自动覆盖。
- 无 GPU 或 EGL 初始化失败：安装 `libosmesa6` 后改用 `MUJOCO_GL=osmesa`，不要加 `--viewer`。仿真时间不等于墙钟时间。
- 完整离线回归：`MUJOCO_GL=egl OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -I -m unittest discover -s tests -v`。含真实 MuJoCo 仿真与脚本化模型反馈；缺少可选检测器时跳过对应测试。不是云端任务成功率或真机验证。

项目原创代码与文档采用 [MIT](LICENSE)。第三方组件遵循各自许可证，见 [THIRD_PARTY.md](THIRD_PARTY.md)。本仓库不含真机控制入口；仿真中关闭机器人自碰撞，保留与场景的碰撞，仿真参数不应直接用于真机。
