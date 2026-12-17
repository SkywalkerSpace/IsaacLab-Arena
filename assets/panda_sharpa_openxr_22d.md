# Panda–Sharpa OpenXR 22 维映射笔记

## 已确认：模型 22 维，现有控制接口 16 维

- `command_panda.sh` 选择 `sharpa_panda`，录制和回放用 `pose` 模式，策略评估用 `joint` 模式。`--action-horizon 16` 和 `ACTION_CHUNK_LENGTH` 的默认值 `16` 是动作序列的**时间步数**，不是手部维度。[脚本入口和控制模式](command_panda.sh#L34-L83) · [评估参数](command_panda.sh#L122-L141)
- 用 `usdcat --flatten` 检查了[左手 USD](usd/franka_panda/panda_left_sharpa_restricted.usd)和[右手 USD](usd/franka_panda/panda_right_sharpa_restricted.usd)：每侧有 7 个 Panda 臂关节和 22 个 Sharpa 手部旋转关节。手部名称与 `_HAND_SUFFIXES` 一致，22 个关节都纳入初始位置和手部执行器。[USD 加载](../isaaclab_arena/embodiments/sharpa_panda.py#L43-L53) · [关节清单](../isaaclab_arena/embodiments/sharpa_dual_arm.py#L32-L59) · [初始状态和执行器](../isaaclab_arena/embodiments/sharpa_dual_arm.py#L137-L157)
- 每手只用 `TRACKED_FINGER_JOINT_SUFFIXES` 中的 16 轴：拇指 4 轴，另外四指各 3 轴。未接入的是五根手指的 `*_MCP_AA` 和 `5_pinky_CMC`；这些轴在 USD 中有角驱动和非零活动范围，不是固定关节。当前动作、观测和 pose 控制都使用这份 16 轴子集。[共享 schema](../isaaclab_arena/utils/sharpa_schema.py#L8-L34) · [joint 动作](../isaaclab_arena/embodiments/sharpa_dual_arm.py#L193-L204) · [观测与 pose 动作](../isaaclab_arena/embodiments/sharpa_dual_arm.py#L260-L294)
- GR00T `sharpa_joint_v1` 的 state/action 都是 `7 + 16 + 7 + 16 = 46` 维。本地 `panda_two_arm_lift_tray_100_replay` 数据集元数据也是 46 维。若全链路改成每手 22 轴，双臂关节 state/action 将变为 **58 维**；旧数据和 checkpoint 不能直接按 58 维使用。[modality 切片](../isaaclab_arena_gr00t/embodiments/sharpa_panda/modality_joint_v1.json#L2-L13) · [本地数据集元数据（若本机存在）](../datasets/panda_two_arm_lift_tray_100_replay/meta/info.json#L109-L166) · [策略输入输出维度检查](../isaaclab_arena_gr00t/policy/sharpa_gr00t_policy.py#L147-L177)

## OpenXR：每手 26 个关节点，不等于 26 个角

`XR_EXT_hand_tracking` 默认关节集为每手 26 个点：掌心 `0`、手腕 `1`、拇指 `2–5`、食指 `6–10`、中指 `11–15`、无名指 `16–20`、小指 `21–25`。拇指包含掌骨、近节、远节、指尖；其余各指包含掌骨、近节、中节、远节、指尖。代码接收 `(26, 3)` 位置、`(26, 4)` 四元数和 `(26,)` 有效性数组。实际能否稳定估计某个轴取决于头显运行时提供的追踪质量。[输入形状与腕部校验](../isaaclab_arena/embodiments/sharpa_xr_input.py#L19-L50) · [OpenXR 追踪接入](../isaaclab_arena/embodiments/sharpa_xr_input.py#L123-L150)

当前只使用手腕四元数，其余手指主要用相邻骨段的**无符号夹角**；这个夹角不能独立区分屈伸和侧摆。拇指的 `CMC_FE`、`CMC_AA` 已由拇指掌骨方向相对掌坐标系的投影估计；已有的 `CMC_AA` 不是缺失的 `MCP_AA`。[夹角计算](../isaaclab_arena/embodiments/sharpa_xr_input.py#L23-L25) · [掌坐标系与 16 轴映射](../isaaclab_arena/embodiments/sharpa_xr_input.py#L60-L82)

## 拟议的每手 22 轴映射

| 手指 | OpenXR 点位 | Sharpa 输出 | 解算思路 |
| --- | --- | --- | --- |
| 拇指 | `2–5` | `CMC_FE`、`CMC_AA`、`MCP_FE`、`MCP_AA`、`IP`（5） | 掌骨相对掌部解算 CMC 两轴；近节相对掌骨联合解算 MCP 两轴；远节相对近节估计 IP。 |
| 食指、中指、无名指 | `6–10`、`11–15`、`16–20` | 每指 `MCP_FE`、`MCP_AA`、`PIP`、`DIP`（共 12） | 近节相对掌骨联合解算 MCP 屈伸与有符号侧摆；中节、远节相对各自上一级骨段估计 PIP、DIP。 |
| 小指 | `21–25` | `CMC`（USD 名称 `5_pinky_CMC`）、`MCP_FE`、`MCP_AA`、`PIP`、`DIP`（5） | 掌骨 `21` 相对掌部估计收掌轴；近节 `22` 相对掌骨 `21` 解算 MCP 两轴，避免把收掌和侧摆合成一个信号。 |

1. **换用不依赖小指的掌部参考系。** 当前横向向量为 `positions[7] - positions[22]`，小指运动可能带着参考系一起转。可先验证 OpenXR `PALM` 姿态；若无效，用手腕和食指、中指、无名指的掌骨点构造参考系。[现有参考系](../isaaclab_arena/embodiments/sharpa_xr_input.py#L45-L71)
2. **按机器人局部关节轴求角。** 用自然张手姿势标定零位，左右手分别验证方向和符号。根据 USD 局部轴、关节链顺序和限位解算，不直接把人手四元数拆成欧拉角后赋给机器人。现有控制器已有限幅和速率约束，但不会替代手部姿态解算。[手部目标更新](../isaaclab_arena/embodiments/sharpa_xr_action.py#L251-L265)
3. **实测可观测性。** 采集静止、张指/并指、单指屈伸和小指收掌的原始位置、姿态与有效性。检查侧摆是否能和屈伸区分、信号是否大于静止抖动。四根非拇指的 `MCP_AA` 仿真限位约为 ±2°，特别需要验证抖动和饱和。优先确认小指 `CMC` 与 `MCP_AA` 能否分开；如果某轴无法可靠估计，可保留 22 维接口并给该轴固定或耦合目标，但不能称为 22 轴独立遥操作。

## 若后续实施，需要同步的接口

- **OpenXR 包：** 现有每手 `7` 个腕部位姿 + `1` 个腕部标志 + `16` 个手关节目标 + `1` 个手部标志 = **25**；扩展后为 **31**，双手从 **50** 改为 **62**。这与关节模式下双臂从 **46** 变为 **58** 是不同的接口。[包字段定义](../isaaclab_arena/utils/sharpa_schema.py#L35-L44) · [OpenXR 输出包](../isaaclab_arena/embodiments/sharpa_xr_input.py#L108-L143)
- **录制与回放：** 同步 XR 控制器、Mimic 的动作打包/拆包、关节动作和观测；旧录制命令不含新增 6 轴的遥操作目标，补零只能作为兼容策略，不能当作真实示范。[XR 控制器](../isaaclab_arena/embodiments/sharpa_xr_action.py#L90-L105) · [Mimic 命令处理](../isaaclab_arena/embodiments/sharpa_mimic.py#L79-L111)
- **训练与评估：** 同步回放特征提取、LeRobot 列名与 modality 切片、GR00T 策略和 checkpoint 输入输出容量。建议另建版本化布局，不要直接覆盖 `sharpa_joint_v1`。共享 schema 还服务于其他 Sharpa embodiment，若只改 Panda，要避免无意间改变其他配置。[数据特征提取](../isaaclab_arena_gr00t/lerobot/sharpa_dataset.py#L59-L84) · [转换器布局分支](../isaaclab_arena_gr00t/lerobot/convert_hdf5_to_lerobot.py#L254-L258) · [GR00T 动作拼接](../isaaclab_arena_gr00t/policy/sharpa_gr00t_policy.py#L157-L177)

本文为代码、USD 和数据集元数据的静态检查记录。22 轴方案尚未实施，也未做头显或仿真实测。
