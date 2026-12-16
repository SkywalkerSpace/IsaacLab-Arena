# Panda 双臂多任务 RLinf

一个 GR00T N1.6 actor 和一套 PPO 同时训练多个 Arena 双臂任务。RLinf 只注册一个环境 ID：`panda_two_arm_multitask`。训练时 bridge 为每个任务启动独立的 Isaac Sim 子进程，按 YAML 中的顺序固定分配 slot，再把每个任务的观测、指令、奖励和结束状态合成同一个 batch。每个任务有自己的场景与成功条件，episode 结束后仍然重置到原任务。

第一版只支持单 GPU、一个 env worker、一个 rollout stage，不支持录视频。默认配置只启用仓库中已有的 `panda_two_arm_lift_tray`；要真正混训，需接入第二个真实任务。这个目录不改变现有单任务入口。

## 配置训练任务

编辑 [isaaclab_ppo_gr00t_n1d6_panda_two_arm.yaml](isaaclab_ppo_gr00t_n1d6_panda_two_arm.yaml) 的 `env.train`：

```yaml
env:
  train:
    total_num_envs: 2
    init_params:
      id: panda_two_arm_multitask        # 不要改成子任务的 ID
    tasks:
      - id: panda_two_arm_lift_tray
        num_envs: 1
        instruction: 'put the two objects in the tray and then lift the tray'
      - id: panda_two_arm_second_task     # 示例：替换成自己的任务名
        num_envs: 1
        instruction: 'Use the exact prompt from this task’s SFT data.'
        factory: my_tasks.two_arm:build_second_task
        kwargs: {}                      # 可选，传给 factory 的额外参数
```

- `id` 必须唯一。`total_num_envs` 必须等于所有 `tasks[].num_envs` 之和；`1+1` 每个 rollout chunk 给两个任务各一个 slot，`3+1` 则按 `3:1` 分配 slot。完成的 episode 数不一定按同样比例分布。
- `instruction` 是模型输入，不会改环境的物理目标。应使用该任务 SFT 的指令。托盘示例保留历史 SFT prompt；当前仓库的托盘环境实际以放置成功结束，不会等到托盘被举起。
- 托盘任务自带 factory，其他任务需要提供 `factory: 模块:函数`，并确保模块在启动时的 `PYTHONPATH` 上。不要把任务列表写到 `init_params.id`，也不要用 `--num_envs` 代替任务配额。

### Factory 接口

`build_second_task(*, seed: int, randomize_object_poses: bool, **kwargs)` 返回 **已 build 的 `IsaacLabArenaEnvironment`**，例如在函数内用已有的 `SecondTaskEnvironment().build(SecondTaskEnvironmentCfg(...))`。不要返回 `gym.make(...)` 的结果，也不要在 factory 中启动 `AppLauncher`；bridge 会在 Isaac Sim 子进程启动后导入 factory，并负责创建仿真 env。每个子环境必须满足：

- 和托盘 SFT 共用四路相机键、双臂/双手关节顺序、46 维关节状态及绝对关节目标接口，兼容同一个 GR00T processor（包括相机输入和归一化统计）。每次模型推理执行 16 步动作。
- 有名为 `success` 的 termination term，失败和超时独立。bridge 将成功映射为奖励 `1`，其余为 `0`，并保留终止时的真实观测。当前逻辑不继承任务原本的稠密奖励。
- 实际 episode 长度不超过 YAML 继承的 `max_episode_steps`（默认 512 个控制步）。如需提高上限，训练与评估各自设置；`max_steps_per_rollout_epoch` 是另一个参数，必须是 16 的倍数。

## 启动和分任务评估

使用托盘单任务入口的同一套 [Linux/CUDA 与 RLinf 0.3.0 安装](../rlinf_panda_two_arm_lift_tray/README.md)，并用一个覆盖目标任务且接口一致的双臂 SFT checkpoint 初始化。运行：

```bash
cd assets/rlinf_panda_two_arm
export SFT=/absolute/path/to/shared-two-arm-sft-checkpoint

bash run.sh check "$SFT"  # 检查 checkpoint 和 slot 配额，不创建仿真
ARENA_RLINF_EVAL_TASK=panda_two_arm_lift_tray bash run.sh play "$SFT"
# 配好第二个任务后，先分别检查同一个 SFT checkpoint 在两个任务上的表现。
ARENA_RLINF_EVAL_TASK=panda_two_arm_second_task bash run.sh play "$SFT"

# 第一次先做 1+1、短 rollout，验证显存、双任务采样和一次 PPO update。
ARENA_RLINF_TRAIN_STEPS=128 bash run.sh train "$SFT" --max_iterations 1

# 用同一个训练产出的 full_weights.pt 分别评估两个任务。
export ARENA_RLINF_EVAL_WEIGHTS=/absolute/path/to/full_weights.pt
ARENA_RLINF_EVAL_TASK=panda_two_arm_lift_tray bash run.sh play "$SFT"
ARENA_RLINF_EVAL_TASK=panda_two_arm_second_task bash run.sh play "$SFT"
```

`play` 每次只跑 `ARENA_RLINF_EVAL_TASK`（默认托盘），用 `ARENA_RLINF_EVAL_ENVS` 控制该任务的评估 slot 数（默认 `1`），不沿用训练配额。分别记录 `eval/success_once` 和 `eval/num_trajectories`；训练日志里的聚合成功率不能替代分任务评估。`check` 不会导入或运行任务 factory，接入时要对每个任务实际执行一次 `play`。

可用 `CUDA_VISIBLE_DEVICES` 指定单张 GPU，`LAB_ROOT`、`PYTHON_BIN`、`GROOT_ROOT` 指向已有安装。`ARENA_RLINF_LOG_DIR` 是 `logs/rlinf` 的输出根目录。继续训练时，先取消评估权重变量，再用 `ARENA_RLINF_RESUME_DIR` 指向 `global_step_N` 目录（内含 `actor/`）；不要把换任务配额当成原训练的无缝续跑。

不同任务分别启动仿真实例，所以 `1+1` 往往比一个仿真实例里的两个托盘副本更耗显存和 RAM。建议先控制 `ARENA_RLINF_TRAIN_STEPS` 和 `ARENA_RLINF_CAMERA_SIZE`，确认模型可用后再加并行数。如果两个任务最终能共用场景和管理器，可再将它们合到同一仿真实例中按 slot 分派，保持上层任务配置不变。

## 不启动仿真的测试

在已装依赖的 IsaacLab Python 环境里，从本目录运行：

```bash
PYTHONPATH="$PWD/../rlinf_panda_two_arm_lift_tray:$PWD/../..${PYTHONPATH:+:$PYTHONPATH}" \
  python test_multitask.py
```

测试用假的子环境检查 Hydra 配置合成、任务配额、动作分发和部分 slot 提前结束时的终止观测拼接，不需要启动 Ray 或 Isaac Sim。
