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

## 单卡低显存配置

`play` 和 `train` 都使用单 GPU 渲染，保留四路 RGB，相机渲染默认从 512×512 降到 384×384。
这减少了渲染和原始图像缓冲区的大小，不修改检查点的视觉处理器。需要进一步减少渲染开销时，
可设置 `ARENA_RLINF_CAMERA_SIZE=256`；要按原始分辨率评估策略时，用 `ARENA_RLINF_CAMERA_SIZE=512`。
降低分辨率可能影响策略表现。

训练默认使用 1 个环境、每个 rollout 窗口 256 步，另启用梯度检查点（降低激活显存，但增加计算）。
BF16、actor/rollout offload、micro batch 1 和 global batch 8 不变。
可用 `ARENA_RLINF_TRAIN_ENVS=2`、`ARENA_RLINF_TRAIN_STEPS=512` 恢复原采样设置；
需要排查梯度检查点时，可用 `ARENA_RLINF_GRAD_CHECKPOINTING=false` 单独关闭。
训练窗口缩短不会改变任务的 episode 超时，也不影响评估窗口（仍为 512 步）。这些设置不保证显存上限。

如果日志提示 `/tmp/ray` 所在文件系统超过 95%，这是磁盘而不是显存。先用
`df -h /tmp /dev/shm /path/to/scratch` 检查挂载，再在启动新的本地 Ray 实例前，将 `RAY_TMPDIR`
设为低于 95% 且有足够空间的可写挂载下的目录。已有的 Ray 实例不会迁移到新目录。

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

### Eagle 配置与 Transformers 版本冲突

如果预检提示 Eagle 不兼容，或 rollout worker 报 `Eagle3_VLConfig` 缺少 `_attn_implementation_autoset`，
请在专用于本任务的 Python 环境中使用当前固定的 Isaac-GR00T N1.6 源码要求的 `transformers==4.51.3`：

```bash
# 将路径改为 run.sh 实际使用的 Python；不要改动共享环境。
export PYTHON_BIN=/path/to/rlinf-venv/bin/python
uv pip install --python "$PYTHON_BIN" --no-deps 'transformers==4.51.3' 'tokenizers>=0.21,<0.22'
CUDA_VISIBLE_DEVICES=3 bash run.sh check "$SFT"
CUDA_VISIBLE_DEVICES=3 bash run.sh play "$SFT"
```

这两项版本有意覆盖 Arena/Isaac Lab 锁定的新版依赖，不替换 RLinf 或 PyTorch。
不要在修复后对同一个环境执行 `uv sync`；它可能恢复锁文件中的版本。

### 不安装 FlashAttention 2

固定的 Isaac-GR00T `e29d8fc` 会在 Eagle3 主干中强制使用 FlashAttention 2。可以选择应用本目录的
[`gr00t_n1d6_sdpa.patch`](gr00t_n1d6_sdpa.patch)，用 PyTorch SDPA 替代；补丁会保留 SigLIP2
各图像和窗口之间的注意力边界。不需要修改 SFT 检查点，也不需要改 Hugging Face 缓存。
从 Arena 仓库根目录运行；如果使用独立的 Isaac-GR00T checkout，把 `GROOT_ROOT` 改为该目录：

```bash
export GROOT_ROOT="$PWD/submodules/Isaac-GR00T"
patch_file="$PWD/assets/rlinf_panda_two_arm_lift_tray/gr00t_n1d6_sdpa.patch"
git -C "$GROOT_ROOT" apply --check "$patch_file" && git -C "$GROOT_ROOT" apply "$patch_file"
cd assets/rlinf_panda_two_arm_lift_tray
CUDA_VISIBLE_DEVICES=3 bash run.sh play "$SFT"
# 同一补丁也用于 train。
```

这会修改 `GROOT_ROOT` 下的 GR00T 源码，建议用本任务专用的 checkout。可用
`git -C "$GROOT_ROOT" apply -R "$patch_file"` 撤销。SDPA 的速度和显存峰值可能与 FlashAttention 2 不同。
