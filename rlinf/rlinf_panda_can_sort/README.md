# Panda can-sort：GR00T N1.6 RL post-training

这个目录通过 `RLINF_EXT_MODULE` 接入 IsaacLab 的 `play/train --rl_library rlinf`，复用 Arena 的 `panda_one_arm_can_sort_random`。不用修改 IsaacLab、RLinf 或 Arena 的核心源码。

## 环境和 checkpoint

- 使用 Linux、支持 BF16 的 NVIDIA GPU、能运行带 RTX 相机的 IsaacLab/Isaac Sim 6.0，以及 IsaacLab 对应的 Python 3.12 环境。默认驱动、仿真、actor 和 rollout 同机运行，三个 worker 都使用第一个可见 GPU；单卡是否足够取决于显存。
- 适配器针对 **RLinf 0.3.0** 的发布包（包含旧路径 `rlinf.envs.isaaclab` 以及 `gr00t_n1d6`）。在一个独立的 IsaacLab 环境准备 `rlinf[embodied]==0.3.0` 和 GR00T N1.6 运行依赖；不要使用 Trocar 文档里的 `rlinf==0.2.0dev2` 或直接替换成 RLinf `main`。可参考 [RLinf 的 N1.6 安装函数](https://github.com/RLinf/RLinf/blob/main/requirements/install.sh) 和 [N1.6 依赖清单](https://github.com/RLinf/RLinf/blob/main/requirements/embodied/models/gr00t_n1d6.txt)。参考这些 pin 单独准备 GR00T 包、Transformers 和 CUDA 扩展，不要让它们覆盖 Isaac Sim 配套的 PyTorch/CUDA。若 GR00T 没有安装为 Python 包，可设 `GROOT_ROOT` 指向包含 `gr00t/` 的 N1.6 源码目录；RLinf 上游安装配方使用其 Isaac-GR00T fork 的 `n1.6.1-release` 分支。纯 GR00T 训练环境若是 Python 3.10，不能直接拿来启动 IsaacLab。
- 需要**右臂 Panda–Sharpa 的 N1.6 SFT checkpoint**，不是原版 `GR00T-N1.6-3B`，也不是 LIBERO/Trocar 的 checkpoint。用 [Arena 右臂 SFT 流程](../../commands/command_panda_one_arm.sh) 训练时选 `TASK_NAME=panda_one_arm_can_sort_random` 与对应的 `LANGUAGE_INSTRUCTION`。同一套 processor 的 `processor_config.json`、`statistics.json`、`embodiment_id.json` 默认从模型目录读取；若单独保存，用 `ARENA_RLINF_PROCESSOR_PATH` 指定其所在目录。
- 默认 `LAB_ROOT` 是 Arena 旁边的 `IsaacLab`；`PYTHON_BIN` 默认为该 checkout 的 `.venv/bin/python`。必要时用绝对路径覆盖这两个变量，确保该解释器加载的是选定的 IsaacLab checkout。启动脚本不会安装或同步依赖。

## 建议运行顺序

从 Arena 根目录运行（`MODEL` 用绝对路径）：

```bash
MODEL=/abs/path/to/panda-can-sort-sft/checkpoint-10000
RUN=assets/rlinf_panda_can_sort/run.sh

bash "$RUN" check "$MODEL"

# 再用相同 checkpoint 和 SFT 指令，与 Arena 原始闭环基线对照。
ARENA_RLINF_RANDOMIZE=false bash "$RUN" play "$MODEL" --num_envs 1 --video
bash "$RUN" play "$MODEL" --num_envs 1 --video

# 少量环境跑一个训练 epoch，检查是否写出权重，以及成功率是否合理。
bash "$RUN" train "$MODEL" --num_envs 2 --max_iterations 1
```

`check` 验证 CUDA/BF16、RLinf 版本、Hydra 配置、checkpoint metadata 和 converter 注册；它不加载 VLA 权重、不启动仿真。默认指令与 task 定义一致；如果 SFT 用了不同措辞，通过 `ARENA_RLINF_INSTRUCTION` 传入**实际 SFT 指令**。`ARENA_RLINF_EVAL_ROLLOUTS` 控制评测窗口数，不等于严格的回合数。一次窗口默认 512 步；Arena 本身的回合时限仍为 10 秒（50 Hz）。

### Checkpoint 保存、评测和续训

IsaacLab 启动时打印日志根目录。找到 `<run>/panda_can_sort_gr00t_n1d6/checkpoints/global_step_N` 后，仍使用原 SFT `MODEL` 来加载模型结构和 processor：

```bash
STEP=/abs/path/to/global_step_N
ARENA_RLINF_EVAL_WEIGHTS="$STEP/actor/model_state_dict/full_weights.pt" \
  bash "$RUN" play "$MODEL" --video
ARENA_RLINF_RESUME_DIR="$STEP" \
  bash "$RUN" train "$MODEL" --max_iterations 2
```

脚本通过环境变量把路径传到 RLinf 0.3.0 的 `runner.ckpt_path` / `runner.resume_dir`，不走 IsaacLab 针对旧版 RLinf 的 `--checkpoint` 兼容逻辑。

## 行为和限制

- RGB 顺序是 `ego_view` → `right_wrist` → `front_view`。状态与已解码的 absolute joint targets 都按右臂 7 维、右手 22 维排列（需使用 29 维关节数据训练的 checkpoint）。相对动作由 N1.6 processor 反解；适配器不二次加关节位置，也不启用 RLinf 针对归一化动作的额外噪声/裁剪。
- PPO 使用 Flow-SDE、GAE、value head 和 FSDP。第一版保留模型原始 16 步预测，但**每次只执行第一个动作**，避免上一个回合的剩余动作落到 IsaacLab 自动 reset 后的新回合。吞吐会低于 Arena 每次执行 16 步的评测；比较时也把 Arena 的 `ACTION_CHUNK_LENGTH` 设为 `1`。
- 沿用 Arena 的成功、错盒、掉罐、超时判断。只有正确入盒给 `+1`。RLinf 统计成功用奖励而非 `terminated`，直接使用 IsaacLab 的原生 autoreset，不做第二次 reset；终止观测取自 reset 前的 `final_obs`。
- 在拿到有效 `play` 结果之前，不把这套配置视作已验证训练环境。固定布局不成功时，先检查 SFT 指令、相机、关节和动作映射，再调 PPO。

CPU 契约测试（只需 NumPy 和 PyTorch）：

```bash
python -m unittest discover -s assets/rlinf_panda_can_sort -v
```
