# 依赖来源与许可

根目录的 MIT 许可证仅覆盖本项目原创代码与文档。这里列出运行时实际用到的上游子集；仓库不含任何上游的 Git 历史、ROS 节点、SDK、部署环境或真机数据。

## 随仓库提供

- **Walker 仿真接口**：从 [agentic_robotics](https://github.com/relliant/agentic_robotics) 的 Walker 仿真开发版本独立提取，保留 [MIT 声明](LICENSE)。这个子集不提供原工程的其他 CLI、Isaac 场景和 G1 控制栈。
- **带手 Pro 机器人**：[UBTECH-Robot/tiangong2pro_tf](https://github.com/UBTECH-Robot/tiangong2pro_tf/tree/e30bb8a3d654aa9202e0629ff48102c40d034236)，[Apache-2.0](third_party/tiangong2pro_tf/LICENSE)。仅选取原始 `src/tiangong2pro_urdf/urdf/tiangong2.0_pro_with_hands.urdf` 和所引用的 63 个 STL。URDF SHA-256：`3b1c9fc9580be0d0aaa18365569654abe272d13b96178bb4566d9765fc3a193b`。仿真时在内存中挂接自由根、传感器、足底碰撞代理、驱动及相机；不覆写原始模型。
- **步态策略**：[Open-X-Humanoid/TienKung-Lab](https://github.com/Open-X-Humanoid/TienKung-Lab/tree/e09a70b6b5144ba5d2dca64f891cb093a0c15ee0)，保留 [BSD-3-Clause 声明](third_party/TienKung-Lab/LICENSE)。本仓库提供的是 `Exported_policy/walk.pt` 的 ONNX 导出，不是重新训练的策略。原始文件 SHA-256：`b9e2fcba9092f5d8689f4f5519d811d84e4aac8086133062ff98752cd78f0c6c`；[导出工具](third_party/TienKung-Lab/deploy/tienkung_velocity/tools/export_walk.py)使用 opset 17，输入 `obs[750]`，输出 `action[20]`。随附的 `walk.onnx` SHA-256：`c0467b7fd41b2f6dd44f593fa627f7368c00752a358a2956b8fa946da18b48ad`。日常运行不需 Torch、ONNX 转换工具或原始 `.pt`。
- **底层控制器**：[tienkung_velocity](third_party/TienKung-Lab/deploy/tienkung_velocity) 是 TienKung-Lab 衍生部署版本的 C++17 控制与 pybind11 绑定，随附源文件和该版本的 BSD-3-Clause 许可证。它补充了步态相位、制动和站立切换逻辑，不是上述官方训练仓库原生提供的部署 API。不依赖外部工作区、ROS 或预编译静态库。

## 准备时另行获取

- **ONNX Runtime**：[Microsoft ONNX Runtime CPU 1.16.3](https://github.com/microsoft/onnxruntime/releases/tag/v1.16.3)。Linux x64 压缩包 SHA-256：`b072f989d6315ac0e22dcb4771b083c5156d974a3496ac3504c77f4062eb248e`。准备脚本将其 `LICENSE` 和 `ThirdPartyNotices.txt` 与共享库一起放在虚拟环境的 `walker_ort` 下。编译还使用系统 Eigen3 与虚拟环境的 pybind11。
- **Scene13 厨房**：从[公开数据快照](https://github.com/relliant/agentic_robotics/tree/44e963d72fc86ebc27993a45964c9279ca87cc45/assets/locomanilab/scene13)仅读取场景子目录。`scene13_asset_provenance.json` 的 SHA-256 为 `d82d72c5e62e7faca9c30f3e530ecf958ba0a60d3dc16d06d07b0fa51d74d76b`；1,526 个文件合计 33,102,905 字节。逐个核对长度和 SHA-256 后才安装。也可提供含该清单的离线副本。
- **原始来源**：清单记录了 [GammaRobotics/LocoManiLab](https://huggingface.co/datasets/GammaRobotics/LocoManiLab/tree/c046046d93583255fdd4643cb094f76434e4ae2f)、[allenai/molmospaces](https://huggingface.co/datasets/allenai/molmospaces/tree/5f802a46816ffc3520e59b5ef49fa8dafee8eeca) 以及 `humanoid_benchmark` 修订 `2f96b798aa85e32444db582f4ca9bfdefe79c7f3`。公开可下载不等于获得再分发许可。按原始数据集和各资产的使用条款取得并使用数据；本仓库不为它们授予许可。
- **可选模型**：Grounding DINO、Qwen 等权重不包含在内，使用者自行获取并遵守相应条款。基础 Python 环境按 [uv.lock](uv.lock) 从 PyPI 安装，各包使用其上游许可证。
