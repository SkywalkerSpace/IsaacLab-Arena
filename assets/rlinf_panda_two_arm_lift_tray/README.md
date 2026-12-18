# 双臂 Panda 托盘任务（RLinf）

用 [`run.sh`](run.sh) 检查、评估或训练双臂 Panda 托盘任务的 GR00T N1.6 策略。

## 准备

- 在 Linux 环境中运行，需要支持 CUDA BF16 的 NVIDIA GPU，以及装有 **RLinf 0.3.0** 的 Isaac Lab Python 3.12 环境。默认配置可直接使用原版 pip 包，不需要修改 `site-packages`。仅在使用修改版源码时设置 `RLINF_ROOT`。
- 准备此任务的 GR00T N1.6 SFT 检查点目录（含 `config.json` 和模型权重）。处理器文件默认也在该目录；如果单独存放，设置 `ARENA_RLINF_PROCESSOR_PATH` 指向与该检查点配套的目录。模型的 `action_horizon` 可以大于 16（例如 50）；处理器的动作索引仍需为 `0` 到 `15`，四组动作均为 `RELATIVE / NON_EEF / DEFAULT`，各自以同组实测关节为基准，且 `use_relative_action` 为 `true`。这些是训练时保存的配置，不要手动修改检查点文件来通过预检。
- 脚本默认在 Arena 仓库旁寻找 `IsaacLab`，可用 `LAB_ROOT` 指定其他位置。Python 按 `PYTHON_BIN` → 已激活的虚拟环境（`VIRTUAL_ENV`）→ `IsaacLab/.venv/bin/python` 的顺序选择。如需从源码导入 GR00T，可设置 `GROOT_ROOT`。

## 快速开始

在 IsaacLab-Arena 仓库根目录执行，将 `SFT` 替换为实际路径：

```bash
cd assets/rlinf_panda_two_arm_lift_tray

export RLINF_ROOT=/home/mayuhang/RLinf
export RAY_local_fs_capacity_threshold=1.0
export CUDA_VISIBLE_DEVICES=3
export ARENA_RLINF_LOW_RAM=1
unset RLINF_ROOT ARENA_RLINF_NOISE_ANNEAL ARENA_RLINF_PROXIMAL_KL_BETA  # 使用原版 RLinf 与默认配置
export ARENA_RLINF_EVAL_ROLLOUTS=120
export ARENA_RLINF_EVAL_SEED=43
export ARENA_RLINF_TRAIN_ENVS=4
export ARENA_RLINF_TRAIN_STEPS=512
export ARENA_RLINF_VIDEO_DIR=/home/mayuhang/IsaacLab-Arena/outputs
export ARENA_RLINF_LOG_DIR=/home/mayuhang/IsaacLab-Arena/models

export SFT=../../models/panda_two_arm_lift_tray_100/checkpoint-50000/

export STEP=/home/mayuhang/IsaacLab-Arena/models/logs/rlinf/20261216-04-11-42-panda_two_arm_lift_tray/panda_two_arm_lift_tray_gr00t_n1d6/checkpoints/global_step_50

unset ARENA_RLINF_EVAL_WEIGHTS ARENA_RLINF_RESUME_DIR


bash run.sh check "$SFT"  # 检查运行环境、模型和任务配置，不启动训练或评估
ARENA_RLINF_SIM_DEVICE=gpu bash run.sh play "$SFT" --num_envs 1 --video  # 评估 SFT 策略
ARENA_RLINF_EVAL_WEIGHTS="$STEP/actor/model_state_dict/full_weights.pt" \
  ARENA_RLINF_SIM_DEVICE=gpu bash run.sh play "$SFT" --num_envs 1 --video  # 评估 PPO 策略
# 使用本地修改版 RLinf，以整轮样本记录 explained variance。
export RLINF_ROOT=/path/to/RLinf
bash run.sh train "$SFT" --max_iterations 10  # 从 SFT 开始，在第 10 轮评估并保存

# 续训时，先将 STEP 改为上面这次 16 步训练的 global_step_50 目录
ARENA_RLINF_RESUME_DIR="$STEP" bash run.sh train "$SFT" --max_iterations 500

```

```bash
awk '
  NR==FNR { cur=$1; next }
  {
    printf "memory.current: %.2f GB\n", cur/1024/1024/1024
    if ($1 == "max") {
      print "memory.max:     unlimited (max)"
    } else {
      printf "memory.max:     %.2f GB (%.1f%%)\n", $1/1024/1024/1024, cur/$1*100
    }
  }
' /sys/fs/cgroup/memory.current /sys/fs/cgroup/memory.max
```

## 双卡训练（FSDP）

在本目录执行，先按上面的快速开始设置 `SFT`。`train` 和 `check` 支持容器内按升序排列的相邻 GPU 编号，例如 `CUDA_VISIBLE_DEVICES=2,3` 或 `0,1`；`play` 仍用单卡。`run.sh` 会让 RLinf 在选中的两张卡上各启动一个 actor、rollout 和仿真 worker；actor 使用 `full_shard` 分片，不需要另外启动 `torchrun`。现有 actor FP32 配置不变，global batch 为 `8`。如果完整更新仍然显存不足，可先把 `ARENA_RLINF_MICRO_BATCH_SIZE` 降到 `1`。

```bash
# 预检：只检查配置、GPU 和检查点，不运行训练。
CUDA_VISIBLE_DEVICES=2,3 ARENA_RLINF_TRAIN_ENVS=4 ARENA_RLINF_MICRO_BATCH_SIZE=4 \
  bash run.sh check "$SFT"

# 显存冒烟：跳过 critic-only 热身，确认完整 PPO 更新和保存能跑通。
  CUDA_VISIBLE_DEVICES=2,3 ARENA_RLINF_TRAIN_ENVS=2 ARENA_RLINF_CAMERA_SIZE=256 ARENA_RLINF_MICRO_BATCH_SIZE=1 \
  ARENA_RLINF_CRITIC_WARMUP_STEPS=0 bash run.sh train "$SFT" --max_iterations 2

# 正式训练：从同一 SFT 重新开始，保留配置的 critic 热身。
CUDA_VISIBLE_DEVICES=2,3 ARENA_RLINF_TRAIN_ENVS=4 ARENA_RLINF_CAMERA_SIZE=512 ARENA_RLINF_MICRO_BATCH_SIZE=4 \
  bash run.sh train "$SFT" --max_iterations 100
```

双卡训练的环境总数必须能被 `2` 整除（`2` 表示每卡一个环境）。用 `nvidia-smi -l 1` 确认两张卡都在使用，并检查日志是否完成 PPO 更新和保存。单独评估仍用一张卡，例如 `CUDA_VISIBLE_DEVICES=0 ARENA_RLINF_CAMERA_SIZE=256 bash run.sh play "$SFT" --num_envs 1`；对比 SFT 和 PPO 时用相同分辨率。

如果在环境初始化的 `rebuild_cuda_tensor` 处遇到 `pidfd_getfd: Operation not permitted`，先按上面的冒烟命令取消 CUDA allocator 配置。`expandable_segments:True` 会让 PyTorch 在跨进程共享这类 CUDA 显存时使用 `pidfd_getfd`，该调用可能被容器或主机的安全策略拒绝。如果复用已有 Ray 实例，也要确认 worker 没有从 Ray 启动环境继承旧设置。`check` 不会启动仿真子进程，不能验证这条路径。

## 对齐 Arena SFT 与 RLinf play

`train` 和 `play` 每次推理后都连续执行 16 个环境控制步，与 `assets/command_panda.sh evaluate` 的默认执行节奏一致。GR00T 处理器已将相对动作还原为绝对弧度目标；桥接层不再叠加当前角度，只将模型的左臂 7、左手 16、右臂 7、右手 16 按仿真器实际动作项顺序提交。若某个环境在 chunk 中提前结束，剩余旧目标会丢弃；并行时，该环境保持重置关节位姿，直到其他环境执行完当前 chunk。

先用同一个已在 Arena 验证成功的 SFT 检查点看视频：

```bash
CUDA_VISIBLE_DEVICES=3 bash run.sh play "$SFT" --num_envs 1 --video
```

RLinf 的 `play` 和 `train` 共用 [Panda 双臂托盘环境](../../isaaclab_arena_environments/panda_two_arm_lift_tray_environment.py) 中的 `USE_TRAINING_START_POSE`。默认 `False` 保持原始关节起始位姿；改为 `True` 则使用 Panda 回放数据的双臂起始位姿。没有单独的 RLinf 或命令行开关。

与 Arena 对照时，两边还要使用相同的起始位姿、物体随机化、任务指令和超时。`command_panda.sh evaluate` 的脚本默认超时为 30 秒；可设 `EPISODE_LENGTH_S=10 EVAL_SEED=43` 与 RLinf 的默认设置对齐。要单独衡量 16 步动作块训练的效果，请从同一 SFT 检查点重新训练，不要从旧的单步 PPO 检查点续训。

## 主实验：PPO 是否优于 SFT

默认 **4 个训练环境 × 每轮 512 环境步 × 50 轮 = 102,400 个名义采样步**，不是 102,400 个优化器步。每轮名义采样 128 个 chunk，做 16 次优化器更新；前 64 次更新只训练 value head（默认四轮）。热身期间不保存不可续训的 checkpoint；从已完成热身的 checkpoint 续训时不重做热身。只想检查一轮并测试保存时，用 `ARENA_RLINF_CRITIC_WARMUP_STEPS=0`。
每轮采样一个 rollout 窗口，`algorithm.update_epoch` 保持为 1（对当轮数据做一遍 PPO 更新）。任务单局最多 500 步（50 Hz × 10 秒），
所以选 512 个环境步作为采样窗口，即每个环境每轮 32 个动作块。窗口结束不等于 episode 结束；如果所有环境都在块内提前终止，可以少执行几步。
自定义 `ARENA_RLINF_TRAIN_STEPS` 时，窗口长度须是 16 的正倍数，并且每轮采集的动作块样本数（窗口长度 ÷ 16 × 训练环境数）须能被默认 PPO batch size 8 整除。
默认每 10 轮和训练结束时评估；热身结束后按同样节奏保存。滚动清理时固定保留第 10、20、30 轮以及最近两份 checkpoint。训练内评估用于早期筛查；和 SFT 正式对照用下面同一套 `play` 设置。
这个预算参考了 [NVIDIA Isaac Lab 的 Trocar 示例](https://docs.nvidia.com/isaaclab/3.0/experimental-features/rl-post-training-for-vla-models)
和 [RLinf 的 GR00T N1.6 PPO 示例](https://rlinf.readthedocs.io/zh-cn/latest/rst_source/examples/embodied/gr00t.html)，
但不直接套用 LIBERO 的 `Step500`：这里的任务长度和并行环境数不同。

1. **先测 SFT 基线**。正式 PPO 对比统一用训练时的 16 步执行节奏。建议从 4 个并行环境、25 个窗口开始（先确认显存能承受），每个策略至少统计 100 个已结束 episode：

   ```bash
   export CUDA_VISIBLE_DEVICES=3
   EVAL_ENVS=4
   EVAL_WINDOWS=25
   ARENA_RLINF_EVAL_ROLLOUTS="$EVAL_WINDOWS" bash run.sh play "$SFT" --num_envs "$EVAL_ENVS"
   ```

2. **先查首批 log-prob，再运行降 LR 对照**。使用包含诊断的 RLinf 源码，并保持与绿线相同的采样、精度、噪声与奖励设置。先用默认 critic 热身跑一轮诊断（不更新 actor，不续训）：

   ```bash
   export RLINF_ROOT=/path/to/patched/RLinf
   unset ARENA_RLINF_RESUME_DIR ARENA_RLINF_EVAL_WEIGHTS
   ARENA_RLINF_LOGPROB_DIAGNOSTICS=true ARENA_RLINF_VAL_CHECK_INTERVAL=-1 \
     bash run.sh train "$SFT" --max_iterations 1
   ```

   `train/actor/pre_update_*` 只统计**每轮首次 optimizer 更新前**的一个全局 batch（所有 microbatch 和 actor ranks），使用 PPO 的 chunk 聚合和有效样本 mask，对未裁剪的 `new_logprob - old_logprob` 记录绝对值 P50/P95、ratio 超出 PPO 裁剪区间的比例，以及有效和非有限样本数。指标在该轮结束时写出。默认全局 batch 只有 8，单轮比例较粗；如果多轮持续偏离或出现非有限值，先查 actor 重算和 rollout 同步，不要直接改 LR。确认一致性后，从同一 SFT 重新启动，只改 actor LR：

   ```bash
   ARENA_RLINF_LOGPROB_DIAGNOSTICS=true ARENA_RLINF_ACTOR_LR=5e-7 \
     bash run.sh train "$SFT" --max_iterations 30
   ```

3. **用同一设置评估 PPO**。按 `[INFO] Logging to:` 找到本次运行的 `checkpoints/` 绝对路径。保持 SFT 与 PPO 的相机分辨率、并行数、窗口数和随机化设置一致：

   ```bash
   CKPT_ROOT=/path/to/run/checkpoints
   for STEP in 10 20 30; do
     ARENA_RLINF_EVAL_WEIGHTS="$CKPT_ROOT/global_step_$STEP/actor/model_state_dict/full_weights.pt" \
       ARENA_RLINF_EVAL_ROLLOUTS="$EVAL_WINDOWS" bash run.sh play "$SFT" --num_envs "$EVAL_ENVS"
   done
   ```

记录 SFT 和三个 PPO checkpoint 的 `eval/success_once`、`eval/num_trajectories` 和 `eval/timeout_failure`，报告各轮相对 SFT 的成功率差（百分点）。
如果某组不足 100 局，用更多窗口重跑各组；如果只领先几个百分点，不要仅凭一次评估下结论。同一组对比保持 `ARENA_RLINF_EVAL_SEED`、初始姿态、设备和并行数一致；并行 reset 顺序可能不同，等 seed 不代表逐局布局严格配对。

### 新配方与消融

- 先看 `eval/success_once`、`eval/num_trajectories`、`eval/drop_failure` 和 `eval/timeout_failure`。默认 120 个 rollout 窗口；只做冒烟验证时显式设 `ARENA_RLINF_EVAL_ROLLOUTS=1`。
- 将 `RLINF_ROOT` 指向包含 EV 修复的 RLinf 源码，预检会打印实际导入位置。`train/critic/explained_variance` 汇总整轮的 microbatch 和 actor ranks；`rollout/critic_explained_variance` 则使用更新前的采样预测。整轮不足两个有效目标、目标无方差或输入含非有限值时，EV 仍未定义。未修改的 pip 版仍按微批记录训练 EV。value LR 默认 `5e-5`，actor LR 默认 `1e-6`。
- 默认固定 Flow-SDE 噪声 `0.20`，关闭退火和 proximal KL。只有在加载修改版 RLinf 时才可开启 `ARENA_RLINF_NOISE_ANNEAL=true`（100 轮内从 `0.20` 降到 `0.10`）或设正的 `ARENA_RLINF_PROXIMAL_KL_BETA`（例如 `0.02`，约束当轮采样策略的偏移，**不是对初始 SFT checkpoint 的 KL**）。
- 拾取奖励默认关闭；如设 `ARENA_RLINF_PICKUP_BONUS=0.05`，每个物体第一次超过初始高度 `5 cm` 且当步未终止时给 `+0.05`。只检测高度，不检查接触或保持时间。
- 每局首次把任一物体放进托盘，且当步未终止，训练额外给一次 `+0.05`（`ARENA_RLINF_PLACEMENT_BONUS=0` 关闭）。评估禁用这两项塑形奖励，训练与评估的成功率均独立读取原始任务判定。塑形开启时 `env/return` 不再等于 `env/success_once`。

## 显存配置

默认 `actor.model.freeze_vl_backbone: true`。Actor 加载 SFT 权重后、FSDP 包装前冻结整个 VL backbone（包括 SFT 可能训练过的顶部 LLM 层），只把 `action_head` 及其内置的 `value_head` 设为可训练。Critic warmup 期间仍只更新 value head；之后两个 head 一起更新。启动时可查 `Head-only PPO` 日志确认参数量，rollout 和独立评估的前向不变。

冻结可省掉 VL 的梯度、优化器状态和反传激活，不会省掉 VL 权重和前向，也不会降低 Isaac Lab 的渲染显存。首次切换到冻结配置时从原 SFT 权重开始新的 PPO 训练，不要用 `ARENA_RLINF_RESUME_DIR` 恢复旧的未冻结 PPO 优化器：参数组和 FSDP 包装已变更。

使用单卡时，`CUDA_VISIBLE_DEVICES` 接受一个容器内的 GPU 编号（默认 `0`）。例如 `CUDA_VISIBLE_DEVICES=3` 会把 worker 放到编号 `3` 的卡上；worker 内只看到这张卡，所以日志仍可能显示 `cuda:0`。
如果容器本身只暴露了宿主机的一张卡，请用容器内的编号，不要直接照搬宿主机编号。双卡命令见[双卡训练](#双卡训练fsdp)。

每个仿真 worker 在分配给自己的 GPU 上渲染，四路 RGB 相机默认均为 **512×512**。显存不足时，可用
`ARENA_RLINF_CAMERA_SIZE=384` 或 `256` 减少渲染和图像缓冲开销，不改变检查点的视觉处理器；降低分辨率可能影响策略表现。

训练配置使用 FP32 actor 主权重、FSDP BF16 前向与 BF16 rollout；关闭 AMP autocast，启用 rollout offload，默认启用梯度检查点。训练时将 `RLINF_ROOT` 指向支持 `mixed_precision.cast_forward_inputs` 的 RLinf 源码；未修改的 pip 版不会把此配置传给嵌套 FSDP，GR00T 的 FP32 中间特征可能与 BF16 权重冲突。
可用 `ARENA_RLINF_TRAIN_STEPS=256` 缩短训练窗口来排查显存问题，不会改变任务超时或评估窗口。
需要排查梯度检查点时，可用 `ARENA_RLINF_GRAD_CHECKPOINTING=false` 单独关闭。
训练和评估分开测显存：`play` 没有训练 actor；`train` 还需要为反向传播、优化器状态和权重同步留余量。
显存不明时，可以先显式设 `ARENA_RLINF_TRAIN_ENVS=1`，再试 2、4。若需从 512 降到 384/256，先在目标分辨率重测 SFT，且 SFT/PPO 使用相同设置。

## Ray 节点内存不足（系统 RAM）

`ray.exceptions.OutOfMemoryError` 如果写着 `Memory on the node ... used / ... limit`，指的是节点或容器的**系统内存**，不是 CUDA 显存。worker 被 Ray 杀掉后，其他进程可能继续报 Gloo `Connection closed by peer` 或 `ray.kill`；先看最早的 OOM 和 `raylet.out`。

在 **没有旧 Ray 实例的专用训练容器**中，先关闭本次训练不需要的 GR00T 推理服务，再跑一轮低内存配置：

```bash
set -o pipefail
ARENA_RLINF_LOW_RAM=1 bash run.sh train "$SFT" --max_iterations 1 2>&1 | tee train-low-ram.log
```

- `train` 默认关闭它新启动的本地 Ray 的 Python worker 预启动，避免按逻辑 CPU 数创建空闲进程。若已在运行 `ray start` 启动的实例，这些设置不会在连接时生效；请使用新的专用容器，或在确认没有其他任务后重启自己的 Ray。不要停止共享集群。
- `ARENA_RLINF_LOW_RAM=1` 将每个环境每轮的采样窗口从 512 缩到 128 步，以减少 RLinf 在系统内存中缓存的轨迹和模型输入；同时对新启动的 Ray 设置 worker 软上限 16，用于回收多余的空闲 worker，不限制活跃 worker 数。显式设置 `ARENA_RLINF_TRAIN_STEPS` 可覆盖 128。默认训练预算、任务超时、评估窗口、相机分辨率和 OOM 保护阈值不变。
- 如果低内存模式跑通，可尝试 `ARENA_RLINF_LOW_RAM=1 ARENA_RLINF_TRAIN_STEPS=512`，保留原采样预算。若 128 步仍然触发节点 OOM，且空闲 worker 已减少，优先提高容器或节点的 RAM 上限；不要关闭内存监控。缩短窗口不能解决模型加载或优化器本身的固定内存开销。

## 并行评估与成功率

默认 1 个环境；`play --num_envs N` 增加同一张卡上的并行环境数。例如：

```bash
CUDA_VISIBLE_DEVICES=3 bash run.sh play "$SFT" --num_envs 4
nvidia-smi -i 3 --query-gpu=timestamp,memory.used,memory.total --format=csv -lms 500  # 另开终端，使用监控终端看到的 GPU 编号
```

如果单环境约用 12 GiB、目标是整卡峰值 40–45 GiB，先测 4，再测 8；根据实测往上调或在两档之间细调。
显存包含固定模型开销，不按环境数线性增长，也不是硬上限。保持相机分辨率和其他设置不变，以便比较。

`eval/success_once` 是已完成 episode 的成功比例（例如 `0.75` 是 75%）；同时看 `eval/num_trajectories`（样本数）。
环境会在成功、失败或超时时自动重置，所以样本数不等于并行环境数。窗口边界不结束 episode；整次评估结束时尚未完成的 episode 不计入。

`play --video` 按环境分别录制，每个已完成的 episode 保存为独立 MP4：
`<日志目录>/videos/seed_<seed>/env_<编号>/episode_<编号>_success.mp4` 或 `episode_<编号>_failure.mp4`。
文件名采用与 `eval/success_once` 相同的单局判定；未达成成功条件的掉落或超时标为 `failure`。
视频从该局的重置观测开始，以实际终止帧结束；
跨 rollout 窗口的 episode 仍保存在同一个文件中。评估结束时未完成的 episode 不生成 MP4。

用 `ARENA_RLINF_VIDEO_DIR` 指定 MP4 的输出根目录（建议用绝对路径），其他评估日志仍写入默认日志目录：

```bash
ARENA_RLINF_VIDEO_DIR=/path/to/eval-videos bash run.sh play "$SFT" --num_envs 4 --video
```

视频保存到 `<输出根目录>/<时间戳>-panda_two_arm_lift_tray/seed_<seed>/env_<编号>/`。不设置该变量时继续使用默认的 `videos/` 目录。
`eval/return` 是平均累计奖励，不是通用的成功率字段。当前成功条件是两个物体放进托盘，尚不要求把托盘抬起。

如果日志提示 `/tmp/ray` 所在文件系统超过 95%，这是磁盘而不是显存。先用
`df -h /tmp /dev/shm /path/to/scratch` 检查挂载，再在启动新的本地 Ray 实例前，将 `RAY_TMPDIR`
设为低于 95% 且有足够空间的可写挂载下的目录。已有的 Ray 实例不会迁移到新目录。

## 使用 RLinf 检查点

`train` 启动时打印 `[INFO] Logging to:`。默认从 `LAB_ROOT`（Arena 相邻的 `IsaacLab`，除非另有设置）解析该相对路径。
设置 `ARENA_RLINF_LOG_DIR` 可以改用其他根目录；训练日志和模型会写到该目录下的 `logs/rlinf/`。相对的 `ARENA_RLINF_LOG_DIR` 从调用 `run.sh` 时的目录解析。该设置不影响 `check` 或 `play`。

```bash
ARENA_RLINF_LOG_DIR=/path/to/training-output bash run.sh train "$SFT"
```

训练产物不会写回原始 SFT 目录。热身后，每 10 轮及训练结束时保存。保留本次运行第 10、20、30 轮及最近两份 checkpoint，不清理其他运行目录或续训来源。例如第 50 轮的路径如下：

```text
<LAB_ROOT>/logs/rlinf/<时间戳>-panda_two_arm_lift_tray/
  panda_two_arm_lift_tray_gr00t_n1d6/checkpoints/global_step_50/
    actor/model_state_dict/full_weights.pt
```

评估 RLinf 训练后的权重，或恢复训练时，第二个参数仍然是原始 SFT 检查点：

```bash
ARENA_RLINF_EVAL_WEIGHTS=/path/to/global_step_N/actor/model_state_dict/full_weights.pt bash run.sh play "$SFT"
ARENA_RLINF_RESUME_DIR=/path/to/global_step_10 bash run.sh train "$SFT" --max_iterations 50
```

`play` 在 RLinf 完成 rollout worker 初始化后打印 `PPO POLICY LOADED`，并列出实际使用的 PPO 权重和 SFT 基座路径。未设置 `ARENA_RLINF_EVAL_WEIGHTS` 时则打印 `SFT POLICY LOADED (NO PPO WEIGHTS)`。相对的 PPO 权重路径从调用 `run.sh` 时的目录解析。

`--max_iterations` 是训练总迭代上限，续训时要大于已保存的 `N`，不是追加的迭代数。

`ARENA_RLINF_RESUME_DIR` 指向内含 `actor/` 的目录。评估默认运行 120 个 rollout 窗口，可用 `ARENA_RLINF_EVAL_ROLLOUTS` 调整（不是 episode 数）。如需修改任务指令，用 `ARENA_RLINF_INSTRUCTION` 并保持与 SFT 一致；用 `ARENA_RLINF_RANDOMIZE=false` 可关闭物体初始位姿随机化。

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

## detach_critic_input
repo=/home/mayuhang/IsaacLab-Arena
patch_file="$repo/assets/rlinf_panda_two_arm_lift_tray/gr00t_n1d6_detach_critic_input.patch"
site_packages="$repo/.venv/lib/python3.12/site-packages"

### 先检查；通过后才应用。-d 指向 site-packages，不是其下的 rlinf 子目录。
patch --dry-run -p1 -d "$site_packages" -i "$patch_file" &&
patch -p1 -d "$site_packages" -i "$patch_file"
