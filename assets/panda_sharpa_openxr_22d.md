# Panda–Sharpa OpenXR 22 维映射笔记

## 当前接口：单臂、双臂统一每手 22 轴

左右手的 [Panda USD](usd/franka_panda/) 各有 7 个臂关节、22 个 Sharpa 手部旋转关节。[共享关节顺序](../isaaclab_arena/utils/sharpa_schema.py) 用于动作、观测、回放和数据转换；双臂总是左侧在前、右侧在后。

| 接口 | 单臂（右手） | 双臂 |
| --- | ---: | ---: |
| 手部关节目标 | 22 | 44 |
| OpenXR / pose 命令（腕部位姿 7 + 模式 1 + 手部 22 + 标志 1，每手） | 31 | 62 |
| Joint state/action（臂 7 + 手 22，每侧） | 29 | 58 |

[双臂流程](../commands/command_panda.sh) 和 [单臂流程](../commands/command_panda_one_arm.sh) 都在录制和回放时用 `pose`，在关节策略评估时用 `joint`。`--action-horizon 16` 和 `ACTION_CHUNK_LENGTH=16` 仍表示动作序列的**时间步数**。

## OpenXR：26 个关节点，不等于 26 个角

`XR_EXT_hand_tracking` 每手提供 (26, 3) 位置、(26, 4) 四元数和 (26,) 有效性数组。代码用腕部位姿控制机械臂；手指角度由相邻骨段方向估计。[OpenXR 映射](../isaaclab_arena/embodiments/sharpa_xr_input.py)

| 手指 | OpenXR 点位 | Sharpa 输出 | 解算思路 |
| --- | --- | --- | --- |
| 拇指 | `2–5` | `CMC_FE`、`CMC_AA`、`MCP_FE`、`MCP_AA`、`IP`（5） | 掌骨方向相对掌部估计两轴 CMC，再估计 MCP 屈伸、侧摆和 IP 屈伸。 |
| 食指、中指、无名指 | `6–10`、`11–15`、`16–20` | 每指 `MCP_FE`、`MCP_AA`、`PIP`、`DIP`（共 12） | 由掌骨与近节分别估计有符号屈伸和侧摆，再从相邻骨段估计 PIP、DIP 屈伸。 |
| 小指 | `21–25` | `5_pinky_CMC`、`MCP_FE`、`MCP_AA`、`PIP`、`DIP`（5） | 从无名指、小指的 MCP 点间方向估计收掌，再在补偿收掌后的局部参考系估计小指各轴。 |

掌部参考系由手腕和食指、中指、无名指的掌骨基点构造，不随小指运动。遥操作接入或重新获得追踪时，控制器以第一帧有效姿势为相对零位；开始追踪时宜自然张手。控制器按 USD 关节限位和速度上限应用目标。手指跟踪不可靠或几何退化时保持手部目标；有效的腕部追踪仍可用。[动作控制](../isaaclab_arena/embodiments/sharpa_xr_action.py)

拇指的局部屈伸平面和小指收掌仍是几何近似。需要头显实测左右手方向、张指/并指、单指屈伸和小指收掌，检查抖动和饱和（四根非拇指的 `MCP_AA` 限位约 ±2°）。22 个通道不代表已验证头显能稳定、独立地观测全部 22 轴。

## 数据与 checkpoint

[Mimic 命令](../isaaclab_arena/embodiments/sharpa_mimic.py)、[数据特征提取](../isaaclab_arena_gr00t/lerobot/sharpa_dataset.py) 和 GR00T modality（[单臂](../isaaclab_arena_gr00t/embodiments/sharpa_panda/modality_right_arm_joint.json) / [双臂 `sharpa_joint`](../isaaclab_arena_gr00t/embodiments/sharpa_panda/modality_joint.json)）使用同一套 22 轴顺序。不保留 16 轴接口版本。旧的单臂 23 维、双臂 46 维 joint 数据和 checkpoint 不能直接使用；旧 pose 录制也没有新增的 6 个手部目标。需要重新录制、回放、转换并训练，不能把补零当作已采集的示范。
