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

## 一次采集，换机械臂

单臂任务名保留 `panda_one_arm_*`，通过 `SOURCE_EMBODIMENT` 选择采集臂，`EMBODIMENT` 选择后续流程的目标臂。两者默认都是 `sharpa_panda_right_arm`。可跨臂复用的是 50 Hz 的环境局部 Sharpa 掌位姿（XYZ + XYZW）、22 个手部目标及控制标志，不是源臂的关节状态、视频或训练权重。

AUBO 需要通过 `AUBO_I5_SHARPA_USD` 提供已经装好右 Sharpa 的固定底座 USD；本流程不组合或拆分资产。USD 的默认 prim 下应直接有 `right_hand_C_MC`，其坐标轴、手指正方向及关节顺序须与 Panda–Sharpa 一致；臂关节名须匹配 [AUBO 关节顺序](../isaaclab_arena/utils/sharpa_schema.py)。可通过 `AUBO_I5_SHARPA_CALIBRATION` 指定 JSON 文件，覆盖 `home_deg`（6 值）、`mount_xyz`（环境坐标 [m]）、`base_yaw_deg`、`workspace_min` / `workspace_max`（环境坐标 [m]）。[AUBO URDF](usd/aubo_i5/aubo_i5.urdf) 用于核对关节名和限位，不在运行时自动转换：前三轴的扭矩/速度上限是 133 N·m / 2.5964 rad/s，腕部三轴是 13.5 N·m / 3.1105 rad/s。初始姿态、底座和工作空间默认值尚未针对装手后的模型标定；先确认正运动学和轨迹可达性。采集（若用 AUBO）、重解算、Mimic、回放和评估应使用同一套目标校准。

```bash
export TASK_NAME=panda_one_arm_can_sort_random
export SOURCE_EMBODIMENT=sharpa_panda_right_arm
s=commands/command_panda_one_arm.sh
bash "$s" record                         # 已有符合格式的录制可跳过

export EMBODIMENT=sharpa_aubo_i5_right_arm
export AUBO_I5_SHARPA_USD=/absolute/path/to/aubo_i5_right_sharpa.usd
# export AUBO_I5_SHARPA_CALIBRATION=/absolute/path/to/aubo_i5_calibration.json
bash "$s" retarget                       # 目标臂 IK + 源任务物体初始状态，输出不含 RGB 的种子
bash "$s" annotate                       # 在目标臂上重新标注成功和子任务信号
bash "$s" generate
bash "$s" replay-generated               # 重新录制目标臂的三路 RGB、关节观测与关节目标
export DATA_SOURCE=generated
bash "$s" convert
bash "$s" train
bash "$s" open-loop
# 在另一个使用相同变量的终端：bash "$s" serve
bash "$s" evaluate
```

不做 Mimic 扩增时，`retarget` 后直接 `replay-recorded`，再用 `DATA_SOURCE=recorded` 转换和训练。目标文件与原始录制分开，流程不会覆盖源 HDF5。先用少量 episode 检查目标臂的起始掌位姿误差与任务成功率；若工作空间、腕部姿态或碰撞条件不同，源臂成功不代表目标臂也成功。GR00T 使用同一组 modality 键和三路摄像头，但 Panda 的关节策略是 29 维，AUBO 是 28 维，应分别训练和使用各自的 checkpoint。
