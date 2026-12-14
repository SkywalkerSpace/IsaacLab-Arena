# 双臂 Panda 托盘任务（RLinf）

用 [`run.sh`](run.sh) 检查、评估或训练双臂 Panda 托盘任务的 GR00T N1.6 策略。

## 准备

- 在 Linux 环境中运行，需要支持 CUDA BF16 的 NVIDIA GPU，以及装有 **RLinf 0.3.0** 的 Isaac Lab Python 3.12 环境。
- 准备此任务的 GR00T N1.6 SFT 检查点目录（含 `config.json` 和模型权重）。处理器文件默认也在该目录；如果单独存放，设置 `ARENA_RLINF_PROCESSOR_PATH` 指向与该检查点配套的目录。模型的 `action_horizon` 可以大于 16（例如 50）；处理器的动作索引仍需为 `0` 到 `15`，四组关节动作的 `rep` 均为 `RELATIVE`，且 `use_relative_action` 为 `true`。这些是训练时保存的配置，不要手动修改检查点文件来通过预检。
- 脚本默认在 Arena 仓库旁寻找 `IsaacLab`，可用 `LAB_ROOT` 指定其他位置。Python 按 `PYTHON_BIN` → 已激活的虚拟环境（`VIRTUAL_ENV`）→ `IsaacLab/.venv/bin/python` 的顺序选择。如需从源码导入 GR00T，可设置 `GROOT_ROOT`。

## 快速开始

在 IsaacLab-Arena 仓库根目录执行，将 `SFT` 替换为实际路径：

```bash
cd assets/rlinf_panda_two_arm_lift_tray
SFT=../../models/panda_two_arm_lift_tray_100/checkpoint-50000/

CUDA_VISIBLE_DEVICES=3 bash run.sh check "$SFT"  # 检查运行环境、模型和任务配置，不启动训练或评估
CUDA_VISIBLE_DEVICES=3 bash run.sh play  "$SFT"  # 评估 SFT 策略
CUDA_VISIBLE_DEVICES=3 bash run.sh train "$SFT"  # 从 SFT 检查点开始 PPO 训练
```

## 使用 RLinf 检查点

评估 RLinf 训练后的权重，或恢复训练时，第二个参数仍然是原始 SFT 检查点：

```bash
ARENA_RLINF_EVAL_WEIGHTS=/path/to/full_weights.pt bash run.sh play "$SFT"
ARENA_RLINF_RESUME_DIR=/path/to/global_step_N bash run.sh train "$SFT"
```

`ARENA_RLINF_RESUME_DIR` 指向内含 `actor/` 的目录。评估默认运行 1 个 rollout 窗口，可用 `ARENA_RLINF_EVAL_ROLLOUTS` 调整（不是 episode 数）。如需修改任务指令，用 `ARENA_RLINF_INSTRUCTION` 并保持与 SFT 一致；用 `ARENA_RLINF_RANDOMIZE=false` 可关闭物体初始位姿随机化。

运行 `bash run.sh --help` 查看脚本参数。

如果 `uv pip list` 能看到 RLinf，但脚本报找不到包，用同一个 Python 确认版本并显式指定它：

```bash
PYTHON_BIN="$(command -v python)"
uv pip show --python "$PYTHON_BIN" rlinf
PYTHON_BIN="$PYTHON_BIN" bash run.sh check "$SFT"
```
