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
# export ARENA_RLINF_LOW_RAM=1
unset RLINF_ROOT ARENA_RLINF_NOISE_ANNEAL ARENA_RLINF_PROXIMAL_KL_BETA  # 使用原版 RLinf 与默认配置
export ARENA_RLINF_EVAL_ROLLOUTS=50
export ARENA_RLINF_EVAL_SEED=7
export ARENA_RLINF_TRAIN_ENVS=4
export ARENA_RLINF_TRAIN_STEPS=360
export ARENA_RLINF_VIDEO_DIR=/home/mayuhang/IsaacLab-Arena/outputs
export ARENA_RLINF_LOG_DIR=/home/mayuhang/IsaacLab-Arena/models

export SFT=../../models/panda_two_arm_lift_tray_100/checkpoint-50000/

export STEP=/home/mayuhang/IsaacLab-Arena/models/logs/rlinf/20261216-04-11-42-panda_two_arm_lift_tray/panda_two_arm_lift_tray_gr00t_n1d6/checkpoints/global_step_50

unset ARENA_RLINF_EVAL_WEIGHTS ARENA_RLINF_RESUME_DIR

CUDA_VISIBLE_DEVICES=2,3 bash run.sh check "$SFT"
CUDA_VISIBLE_DEVICES=3 bash run.sh play "$SFT" --num_envs 1 --video  # SFT 基线
# 先按下节做单卡或双卡内存冒烟，再启动正式训练。

# 独立评估时，STEP 指向实际已保存的 PPO checkpoint 目录。
STEP=/path/to/checkpoints/global_step_N
CUDA_VISIBLE_DEVICES=3 ARENA_RLINF_EVAL_WEIGHTS="$STEP/actor/model_state_dict/full_weights.pt" \
  bash run.sh play "$SFT" --num_envs 1 --video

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

## 单卡训练

将 `CUDA_VISIBLE_DEVICES` 设为一个 GPU 编号（只有一张卡时用 `0`）。Actor、Isaac Sim 和 rollout 共用这张卡。单卡默认启用 actor CPU offload，以降低采样期间的显存占用，但会增加主机 RAM 和数据传输开销；显存充足时可设 `ARENA_RLINF_ACTOR_OFFLOAD=false`。

```bash
export CUDA_VISIBLE_DEVICES=0
export ARENA_RLINF_TRAIN_ENVS=1 ARENA_RLINF_GLOBAL_BATCH_SIZE=40
export ARENA_RLINF_TRAIN_ROLLOUTS=5 ARENA_RLINF_TRAIN_STEPS=512 ARENA_RLINF_CAMERA_SIZE=256
bash run.sh check "$SFT"
ARENA_RLINF_CRITIC_WARMUP_STEPS=0 bash run.sh train "$SFT" --max_iterations 2
```

这个小预算示例用于检查采样和 actor 更新的显存峰值。正式训练时不设置 `ARENA_RLINF_CRITIC_WARMUP_STEPS=0`，并用独立的 `play` 评估。

## 双卡训练

`CUDA_VISIBLE_DEVICES` 第一张卡跑 actor，第二张卡跑 Isaac Sim 和 rollout（默认 `2,3`，两卡机器用 `0,1`）。Actor 仍是一个 FSDP rank，不跨两张卡切分参数。`play` 只用一张卡。用 `ARENA_RLINF_TRAIN_ENVS` 而不是 `train --num_envs`，让预检和实际训练使用相同的采样预算。

```bash


CUDA_VISIBLE_DEVICES=2,3 \
ARENA_RLINF_PRECISION=fp32 \
ARENA_RLINF_LOGPROB_DIAGNOSTICS=true \
ARENA_RLINF_GLOBAL_BATCH_SIZE=160 \
ARENA_RLINF_CRITIC_WARMUP_STEPS=40 \
bash run.sh train "$SFT" --max_iterations 50

export RLINF_ROOT=/path/to/updated/RLinf
export CUDA_VISIBLE_DEVICES=2,3  # 两卡机器改为 0,1
unset ARENA_RLINF_RESUME_DIR ARENA_RLINF_EVAL_WEIGHTS

bash run.sh check "$SFT"  # 打印 GPU 可用显存、容器 RAM 和精确 batch 预算


CUDA_VISIBLE_DEVICES=2,3 ARENA_RLINF_PRECISION=fp32 ARENA_RLINF_LOGPROB_DIAGNOSTICS=true ARENA_RLINF_GLOBAL_BATCH_SIZE=320 ARENA_RLINF_CRITIC_WARMUP_STEPS=40 ARENA_RLINF_ACTOR_LR=1e-6  bash run.sh train "$SFT" --max_iterations 500

# 预检不会启动仿真。先做专用冒烟 run：跳过热身，检查 actor 反向和优化器显存。
unset PYTORCH_ALLOC_CONF PYTORCH_CUDA_ALLOC_CONF  # 不依赖 expandable_segments 做跨进程相机 IPC
ARENA_RLINF_LOW_RAM=1 ARENA_RLINF_CRITIC_WARMUP_STEPS=0 \
  bash run.sh train "$SFT" --max_iterations 2

# 确认采样和完整更新有余量后，用完整默认预算再做一次上述冒烟（不设 LOW_RAM）。
# 正式实验从同一 SFT 开始，不恢复冒烟 checkpoint。
bash run.sh train "$SFT" --max_iterations 30


ARENA_RLINF_LOGPROB_DIAGNOSTICS=true ARENA_RLINF_ACTOR_LR=1e-6   bash run.sh train "$SFT" --max_iterations 30
```

`ARENA_RLINF_LOW_RAM=1` 把训练环境数从 4 调到 2、全局 batch 从 160 调到 80；每轮 320 个 chunk，仍是每轮 4 个优化 batch，默认第 11 轮开始更新 actor。它降低渲染和 rollout 缓存峰值，但不会降低 actor 固定的权重和优化器开销，不能保证任意 GPU/RAM 都不 OOM。用 `nvidia-smi -l 1` 和容器 `memory.current`/`memory.max` 覆盖采样、首次完整 actor 更新以及保存的阶段。SFT 和 PPO 独立评估时用相同的相机分辨率。

如果在环境初始化的 `rebuild_cuda_tensor` 处遇到 `pidfd_getfd: Operation not permitted`，先按上面的冒烟命令取消 CUDA allocator 配置。`expandable_segments:True` 会让 PyTorch 在跨进程共享这类 CUDA 显存时使用 `pidfd_getfd`，该调用可能被容器或主机的安全策略拒绝。如果复用已有 Ray 实例，也要确认 worker 没有从 Ray 启动环境继承旧设置。`check` 不会启动仿真子进程，不能验证这条路径。

## 对齐 Arena SFT 与 RLinf play

`train` 和 `play` 每次推理后都连续执行 16 个环境控制步，与 `commands/command_panda.sh evaluate` 的默认执行节奏一致。GR00T 处理器已将相对动作还原为绝对弧度目标；桥接层不再叠加当前角度，只将模型的左臂 7、左手 22、右臂 7、右手 22（需使用 58 维关节数据训练的 checkpoint） 按仿真器实际动作项顺序提交。若某个环境在 chunk 中提前结束，剩余旧目标会丢弃；并行时，该环境保持重置关节位姿，直到其他环境执行完当前 chunk。

先用同一个已在 Arena 验证成功的 SFT 检查点看视频：

```bash
CUDA_VISIBLE_DEVICES=3 bash run.sh play "$SFT" --num_envs 1 --video
```

RLinf 的 `play` 和 `train` 共用 [Panda 双臂托盘环境](../../isaaclab_arena_environments/panda_two_arm_lift_tray_environment.py) 中的 `USE_TRAINING_START_POSE`。默认 `False` 保持原始关节起始位姿；改为 `True` 则使用 Panda 回放数据的双臂起始位姿。没有单独的 RLinf 或命令行开关。

与 Arena 对照时，两边还要使用相同的起始位姿、物体随机化、任务指令和超时。`command_panda.sh evaluate` 的脚本默认超时为 30 秒；可设 `EPISODE_LENGTH_S=10 EVAL_SEED=43` 与 RLinf 的默认设置对齐。要单独衡量 16 步动作块训练的效果，请从同一 SFT 检查点重新训练，不要从旧的单步 PPO 检查点续训。

## 主实验：PPO 是否优于 SFT

默认 **4 环境 × 5 窗口 × 512 步 ÷ 16 = 640 chunk/轮**；全局 batch 160、microbatch 1、`update_epoch=1`，每轮计划 **4 次优化**。窗口不是 episode；30–50 条完成轨迹是目标，用 `env/num_trajectories` 验证。若完整配方有内存余量但轨迹偏少，可试 `ARENA_RLINF_TRAIN_ROLLOUTS=8 ARENA_RLINF_GLOBAL_BATCH_SIZE=256`（1024 chunk，仍为 4 次优化）。修改预算时检查 `envs × rollout_epoch × (steps/window ÷ 16)` 可被全局 batch 整除。

默认前 **40 个优化步**只训练 value head；每轮 4 步时，热身固定为 **10 轮**，第 **11 轮**开始更新 actor。Rollout EV 只记录，不阻止解冻；只有显式把 `ARENA_RLINF_CRITIC_WARMUP_MIN_EV` 设为数值才重新启用门槛。改变每轮优化次数时按需调整 `ARENA_RLINF_CRITIC_WARMUP_STEPS`。仅作显存冒烟用 `ARENA_RLINF_CRITIC_WARMUP_STEPS=0`；从已完成热身的 checkpoint 续训时不重做热身。

Actor LR 以 `5e-5` 试跑（可用 `ARENA_RLINF_ACTOR_LR` 覆盖），value LR 默认 `5e-5`，PPO clip 为 `±0.10`。解冻后应检查 action head 权重是否实际变化；使用 BF16 前向时，也要检查更新是否足以跨过 BF16 舍入门槛。热身后，若当前全局 minibatch 的有符号 `approx_kl=-mean(log_ratio)` 超过 `1.5 × 0.01`，丢弃该批梯度并结束本轮优化，不回滚已执行更新。观察 `train/actor/optimizer_batches`、`kl_early_stop` 和 `train/critic/warmup_active`；在 actor 实际更新的轮次验收 `clip_fraction < 0.15`、`approx_kl` 约 `0.01`、`ratio_abs < 0.1`，不要用热身数据代替。默认关闭训练内评估以避免额外仿真显存；不再单独保存热身 checkpoint，热身完成后只在 global step 为 50 的整数倍时保存。用独立 `play` 比较 SFT 和 PPO。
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

   启动时确认 preflight 和 actor 日志的 `algorithm.pre_update_logprob_diagnostics=True`，以及 `RLinf source` 指向预期的源码。`train/actor/pre_update_*` 保留首个全局 optimizer batch，`last_batch_*` 是最后一个 batch，`round_*` 汇总整轮（含首批和全部 actor ranks）。三组都用 PPO 的 chunk 聚合和有效样本 mask，统计未裁剪的 `new_logprob - old_logprob`：min/max/std、绝对值 P50/P95、有效/非有限/非零样本数和 ratio 越界比例。无有限样本时分布统计为 NaN。每轮结束时写入 TensorBoard，并在 actor 日志打印摘要。

   首批为 0 而后续有偏移是可观测的正常结果。`round_ratio_outside_clip_fraction` 检查 ratio 数值是否越界；PPO 的 `clip_fraction` 还取决于 advantage 的符号和是否选中裁剪分支，因此两者不要求相等。若首批多轮持续偏离或出现非有限值，先排查 actor 重算和 rollout 同步。确认后，从同一 SFT 开始用默认 `5e-5` 训练；若做 LR 单因素对照，其余设置保持相同。

3. **用同一设置评估 PPO**。按 `[INFO] Logging to:` 找到本次运行的 `checkpoints/` 绝对路径。保持 SFT 与 PPO 的相机分辨率、并行数、窗口数和随机化设置一致：

   ```bash
   CKPT_ROOT=/path/to/run/checkpoints
   for STEP in 20 30; do
     ARENA_RLINF_EVAL_WEIGHTS="$CKPT_ROOT/global_step_$STEP/actor/model_state_dict/full_weights.pt" \
       ARENA_RLINF_EVAL_ROLLOUTS="$EVAL_WINDOWS" bash run.sh play "$SFT" --num_envs "$EVAL_ENVS"
   done
   ```

记录 SFT 和两个 PPO checkpoint 的 `eval/success_once`、`eval/num_trajectories` 和 `eval/timeout_failure`，报告各轮相对 SFT 的成功率差（百分点）。
如果某组不足 100 局，用更多窗口重跑各组；如果只领先几个百分点，不要仅凭一次评估下结论。同一组对比保持 `ARENA_RLINF_EVAL_SEED`、初始姿态、设备和并行数一致；并行 reset 顺序可能不同，等 seed 不代表逐局布局严格配对。

### 新配方与消融

- 先看 `eval/success_once`、`eval/num_trajectories`、`eval/drop_failure` 和 `eval/timeout_failure`。默认 120 个 rollout 窗口；只做冒烟验证时显式设 `ARENA_RLINF_EVAL_ROLLOUTS=1`。
- 将 `RLINF_ROOT` 指向包含 EV 修复的 RLinf 源码，预检会打印实际导入位置。`train/critic/explained_variance` 汇总整轮的 microbatch 和 actor ranks；`rollout/critic_explained_variance` 则使用更新前的采样预测。整轮不足两个有效目标、目标无方差或输入含非有限值时，EV 仍未定义。未修改的 pip 版仍按微批记录训练 EV。value LR 默认 `5e-5`，actor LR 默认 `5e-5`。
- 默认固定 Flow-SDE 噪声 `0.20`，关闭退火和 proximal KL。只有在加载修改版 RLinf 时才可开启 `ARENA_RLINF_NOISE_ANNEAL=true`（100 轮内从 `0.20` 降到 `0.10`）或设正的 `ARENA_RLINF_PROXIMAL_KL_BETA`（例如 `0.02`，约束当轮采样策略的偏移，**不是对初始 SFT checkpoint 的 KL**）。
- 拾取奖励默认关闭；如设 `ARENA_RLINF_PICKUP_BONUS=0.05`，每个物体第一次超过初始高度 `5 cm` 且当步未终止时给 `+0.05`。只检测高度，不检查接触或保持时间。
- 每局首次把任一物体放进托盘，且当步未终止，训练额外给一次 `+0.05`（`ARENA_RLINF_PLACEMENT_BONUS=0` 关闭）。评估禁用这两项塑形奖励，训练与评估的成功率均独立读取原始任务判定。塑形开启时 `env/return` 不再等于 `env/success_once`。

## 显存配置

默认 `actor.model.freeze_vl_backbone: true`。Actor 加载 SFT 权重后、FSDP 包装前冻结整个 VL backbone（包括 SFT 可能训练过的顶部 LLM 层），只把 `action_head` 及其内置的 `value_head` 设为可训练。Critic warmup 期间仍只更新 value head；之后两个 head 一起更新。启动时可查 `Head-only PPO` 日志确认参数量，rollout 和独立评估的前向不变。

冻结可省掉 VL 的梯度、优化器状态和反传激活，不会省掉 VL 权重和前向，也不会降低 Isaac Lab 的渲染显存。首次切换到冻结配置时从原 SFT 权重开始新的 PPO 训练，不要用 `ARENA_RLINF_RESUME_DIR` 恢复旧的未冻结 PPO 优化器：参数组和 FSDP 包装已变更。

使用单卡时，`CUDA_VISIBLE_DEVICES` 接受一个容器内的 GPU 编号（默认 `0`）。例如 `CUDA_VISIBLE_DEVICES=3` 会把 worker 放到编号 `3` 的卡上；worker 内只看到这张卡，所以日志仍可能显示 `cuda:0`。
如果容器本身只暴露了宿主机的一张卡，请用容器内的编号，不要直接照搬宿主机编号。双卡命令见[双卡训练](#双卡训练fsdp)。

仿真在 rollout 卡上渲染，四路 RGB 相机默认 **512×512**。可通过 `ARENA_RLINF_CAMERA_SIZE=256` 减少渲染显存和原始相机缓冲。降低分辨率可能影响策略表现，SFT/PPO 都须在目标分辨率上重测。GR00T 的视觉处理器仍可能把画面缩放到固定尺寸；训练仅缓存规范的 `eagle_*` 输入，不重复传输别名，并在一轮完成后释放旧 actor rollout。

`ARENA_RLINF_PRECISION=bf16` 或 `fp32`（默认）同时切换 actor FSDP 参数、梯度归约、buffer 和 rollout 模型精度。两档都保留 FP32 actor 主权重和 FP32 权重同步 bucket，并关闭 AMP autocast。`train`、`play` 和 `check` 使用同一个开关；启动时查看预检的 `PPO precision` 行确认实际配置。对比 SFT 和 PPO 时使用相同的 `play` 精度。

```bash
ARENA_RLINF_PRECISION=bf16 ARENA_RLINF_CRITIC_WARMUP_STEPS=40 ARENA_RLINF_LOGPROB_DIAGNOSTICS=true \
  bash run.sh train "$SFT" --max_iterations 1
ARENA_RLINF_PRECISION=fp32 ARENA_RLINF_CRITIC_WARMUP_STEPS=40 ARENA_RLINF_LOGPROB_DIAGNOSTICS=true \
  bash run.sh train "$SFT" --max_iterations 1
```

训练默认启用 rollout offload 和梯度检查点。训练时将 `RLINF_ROOT` 指向支持 `mixed_precision.cast_forward_inputs` 的 RLinf 源码；未修改的 pip 版不会把此配置传给嵌套 FSDP，GR00T 的 FP32 中间特征可能与 BF16 权重冲突。
可用 `ARENA_RLINF_TRAIN_STEPS=256` 缩短训练窗口来排查显存问题，不会改变任务超时或评估窗口。
需要排查梯度检查点时，可用 `ARENA_RLINF_GRAD_CHECKPOINTING=false` 单独关闭。

### 对照 rollout 整批与单样本前向

在使用本地修改版 `RLINF_ROOT` 的同步训练中，设置 `ARENA_RLINF_BATCH_VS_SINGLE_PROBE=true` 开启（默认关闭）。
每轮每个 rollout worker 只取首个多样本 batch 的第 0 个样本，保持同一份已处理输入、文本 padding、图片顺序和权重，
额外跑一次单样本 backbone、state encoder 和单步 DiT；复用整批采样时的 `x_t` 和去噪索引，不重新跑 processor 或采样轨迹。
至少需要一个 batch 的实际大小大于 1。它可以和 `ARENA_RLINF_TRANSITION_DIAGNOSTICS=true` 一起开，也可以独立开。

TensorBoard 的 `rollout/batch_vs_single/` 下先看 `attention_mask_mismatch_count` 与 `image_mask_mismatch_count`，
再看 `raw_backbone_abs_max`、`backbone_abs_max`（`vlln` 后）、`state_abs_max` 和 `v_t_abs_max`。
文本 mask 一致时，backbone 比较覆盖该样本的所有有效 token 和通道；mask 不一致时不报告 backbone 差值。
多 rollout worker 时指标放在各自的 `rank_<N>/` 子目录。零差异仅代表这次选中的样本和去噪步，不能排除其他样本上的 batch 效应。

要继续定位 Eagle 内部，设置 `ARENA_RLINF_EAGLE_LAYER_PROBE=true`（也会开启上述同 worker 对照）。
在 `rollout/batch_vs_single/eagle/` 下按 `vision/patch_input` → `vision/patch_embedding` → `vision/embeddings` →
`vision/layer_NN` → `vision/output` → `projector/input` → `projector/output` → `text/input` → `text/layer_NN` →
`text/output` 的顺序看 `abs_max` 和 `abs_mean`。`vision/patch_input` 比较实际送入 patch 投影的像素数据。
`text/input` 是注入图像特征后的序列，`text/output` 包括最终归一化；`peak_token` 是原序列位置，`peak_is_image=1` 表示图像占位 token，
`peak_batch` / `peak_single` 是同一坐标的原值。`projector/*_token_delta` 检查视觉 token 总数，`*_mismatched_samples` 检查每个样本的占位符数。
`vision/backend_*` 和 `text/backend_*` 记录模型当前配置的 attention backend。
此探针仅支持当前 Eagle3 SigLIP2/Qwen 布局（看 `eagle/supported`），会把样本 0 的各层激活暂存到 CPU，有额外搬运开销，默认关闭。

设置 `ARENA_RLINF_EAGLE_NEIGHBOR_PROBE=true` 可在同一个原始 batch 上同时记录 B=4 vs B=1 和固定 B=4 的邻居对照。
每轮每个 worker 只检查首个恰好有 4 个样本的训练 batch；没有 B=4 就不记录这次对照。固定 B=4 的重放只改样本 1–3
的已处理像素（取负，零换成 1），保留样本 0、所有文本、mask、图像尺寸和媒体布局，不重跑 processor、DiT 或采样器。
在 `rollout/batch_vs_single/neighbor/eagle/` 下先确认 `vision/patch_input/abs_max=0`，再查 `vision/layer_00/abs_max`
及后续层；`peak_neighbor` 是重放的峰值坐标原值。该对照只改变图像内容，结果为零不代表所有图像或文本扰动下均无跨样本影响。
训练和评估分开测显存：`play` 没有训练 actor；`train` 还需要为反向传播、优化器状态和权重同步留余量。
显存不明时，可以先显式设 `ARENA_RLINF_TRAIN_ENVS=1`，再试 2、4。若需从 512 降到 384/256，先在目标分辨率重测 SFT，且 SFT/PPO 使用相同设置。

## Isaac Sim 崩溃后出现 Gloo 超时

如果 `EnvGroup` 先报 Isaac Sim `exit code 139`，数小时后才出现 Gloo `Timed out waiting 10800000ms` 或 `Unsupported object type`，先查仿真进程。托盘环境等待 reset/step 观测时会检测子进程是否已退出，并报告退出码；缩短 Gloo 超时不会修复 Isaac Sim 崩溃。

保留启动时打印的 `[Panda RLinf] Console log:` 文件。检查**第一次** `carb.crashreporter` 前的日志和完整原生栈，以及 Kit 日志；同时记录两张 GPU 的显存峰值（`nvidia-smi -l 1`）。如有权限，看同一时间的内核日志是否有 NVIDIA Xid 或 OOM。`139` 表示段错误，不足以判断是 RTX、PhysX、驱动还是内存问题。

用原来的命令重跑，把迭代上限设为 6 或以上以覆盖故障点。如果能复现，做一组只降低相机分辨率的对照：

```bash
CUDA_VISIBLE_DEVICES=2,3 ARENA_RLINF_CAMERA_SIZE=256 \
  bash run.sh train "$SFT" --max_iterations 6
```

保留原运行的环境数、batch 和其他覆盖值不变。若只有 512 失败，优先排查相机/渲染负载；这不是 OOM 的确证。若第 5 轮仍在默认 critic 热身、且没有已保存的 PPO checkpoint，应从原始 SFT 重跑，而不是把日志目录作为恢复点。

如果显存有余量，且每次在约第 5 轮以相同的 SyntheticData / OmniGraph 栈崩溃，可以把每窗口步数和全局 batch 同时减半，例如默认配方用 `ARENA_RLINF_TRAIN_STEPS=256 ARENA_RLINF_GLOBAL_BATCH_SIZE=80` 跑 12 轮。其余设置不变，每轮仍计划优化 4 个 batch。比较上报的 `step request #N`：它是单个仿真子进程的累计控制步请求数（不是物理帧或 PPO 轮次）。若故障仍在相近的 `N`，但移到更后面的 PPO 轮次，优先查仿真累计步数或 episode 触发条件；若仍在第 5 轮附近、`N` 却明显变小，优先查轮次相关的配置或状态变化。这个对照不能单独证明根因。

## Ray 节点内存不足（系统 RAM）

`ray.exceptions.OutOfMemoryError` 如果写着 `Memory on the node ... used / ... limit`，指的是节点或容器的**系统内存**，不是 CUDA 显存。worker 被 Ray 杀掉后，其他进程可能继续报 Gloo `Connection closed by peer` 或 `ray.kill`；先看最早的 OOM 和 `raylet.out`。

在 **没有旧 Ray 实例的专用训练容器**中，先关闭本次训练不需要的 GR00T 推理服务，再跑一轮低内存配置：

```bash
set -o pipefail
ARENA_RLINF_LOW_RAM=1 bash run.sh train "$SFT" --max_iterations 1 2>&1 | tee train-low-ram.log
```

- `train` 默认关闭它新启动的本地 Ray 的 Python worker 预启动，避免按逻辑 CPU 数创建空闲进程。若已在运行 `ray start` 启动的实例，这些设置不会在连接时生效；请使用新的专用容器，或在确认没有其他任务后重启自己的 Ray。不要停止共享集群。
- `ARENA_RLINF_LOW_RAM=1` 将环境和全局 batch 减半，同时给新启动的 Ray 设置 worker 软上限 16，用于回收多余的空闲 worker，不限制活跃 worker 数。任务超时、每个窗口的长度和 OOM 保护阈值不变。
- 如果低内存仍不够，可用 `ARENA_RLINF_TRAIN_ENVS=2 ARENA_RLINF_TRAIN_ROLLOUTS=4 ARENA_RLINF_TRAIN_STEPS=256 ARENA_RLINF_GLOBAL_BATCH_SIZE=64 ARENA_RLINF_CRITIC_WARMUP_STEPS=20`（128 chunk、2 次优化/轮），但不要把这当作 30–50 条轨迹的正式配方。若连这套配置也 OOM，先按实际峰值确认是 actor 固定开销、rollout GPU 渲染开销，还是容器 RAM 不足；不要关闭内存监控。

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

训练产物不会写回原始 SFT 目录。Critic warmup 期间不保存，结束时也不再单独生成 `_warmup` checkpoint。热身完成后，每逢 50 的整数倍 global step 保存到 `checkpoints/global_step_N/`；若热身恰好在该步结束，则按周期正常保存。只保留当前运行最近三份常规 checkpoint，不清理其他运行目录或续训来源。训练结束时不会在非周期步额外保存。例如第 100 步的常规 checkpoint 路径如下：

```text
<LAB_ROOT>/logs/rlinf/<时间戳>-panda_two_arm_lift_tray/
  panda_two_arm_lift_tray_gr00t_n1d6/checkpoints/global_step_100/
    actor/model_state_dict/full_weights.pt
```

已有的热身 checkpoint 和常规 checkpoint 仍可用于评估或续训；第二个参数仍然是原始 SFT 检查点：

```bash
ARENA_RLINF_EVAL_WEIGHTS=/path/to/global_step_N/actor/model_state_dict/full_weights.pt bash run.sh play "$SFT"
ARENA_RLINF_RESUME_DIR=/path/to/global_step_100 bash run.sh train "$SFT" --max_iterations 120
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

rlinf logprob

https://github.com/RLinf/RLinf/issues/1831
