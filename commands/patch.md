# GR00T 访问日志补丁

[run_gr00t_server.patch](run_gr00t_server.patch) 将 `commands/run_gr00t_server.py` 中的两处访问日志改动同步到 Isaac-GR00T 子模块的 `gr00t/eval/run_gr00t_server.py`：新增默认开启的 `access_log` 配置，并在创建服务器时将其传入。补丁不修改 `commands/` 下的文件，也不包含服务器端的日志实现。

## 应用

在 **IsaacLab-Arena 仓库根目录**执行。先检查补丁能否应用，再修改子模块工作区：

```bash
git -C submodules/Isaac-GR00T apply --check ../../commands/run_gr00t_server.patch &&
  git -C submodules/Isaac-GR00T apply ../../commands/run_gr00t_server.patch
```

查看应用后的改动：

```bash
git -C submodules/Isaac-GR00T diff -- gr00t/eval/run_gr00t_server.py
```

如果检查失败，不要强制应用：先确认子模块已初始化，再检查目标文件是否已包含补丁或是否与当前版本不兼容。

## 撤销

如果补丁已应用，在仓库根目录执行：

```bash
git -C submodules/Isaac-GR00T apply --reverse --check ../../commands/run_gr00t_server.patch &&
  git -C submodules/Isaac-GR00T apply --reverse ../../commands/run_gr00t_server.patch
```

## `server_client.py` 补丁

[server-client.patch](server-client.patch) 只更新 Isaac-GR00T 子模块的 `gr00t/policy/server_client.py`，同步服务端访问日志以及客户端收发超时、可选重试和 socket 清理逻辑。补丁不包含 `trainer.py` 或 `run_gr00t_server.py` 的改动。

服务端访问日志默认关闭，客户端重试默认关闭。如果还要应用上面的入口脚本补丁，请先应用本补丁，确保服务端构造器支持 `access_log` 参数。

在 **IsaacLab-Arena 仓库根目录**检查并应用：

```bash
git -C submodules/Isaac-GR00T apply --check ../../commands/server-client.patch &&
  git -C submodules/Isaac-GR00T apply ../../commands/server-client.patch
```

查看改动：

```bash
git -C submodules/Isaac-GR00T diff -- gr00t/policy/server_client.py
```

撤销前，如果也应用了入口脚本补丁，请先撤销入口脚本补丁，再执行：

```bash
git -C submodules/Isaac-GR00T apply --reverse --check ../../commands/server-client.patch &&
  git -C submodules/Isaac-GR00T apply --reverse ../../commands/server-client.patch
```

## GR00T 精简 checkpoint

[gr00t_trainable_checkpoint.patch](gr00t_trainable_checkpoint.patch) 和 [freeze_gr00t_llm.patch](freeze_gr00t_llm.patch) 以本地 `Isaac-GR00T-e29d8f` 为基准，保留其中自定义的 `create_optimizer()`。从 **IsaacLab-Arena 仓库根目录**检查和应用；若两个目录不相邻，请设置 `GROOT_ROOT` 为实际路径：

```bash
export GROOT_ROOT="${GROOT_ROOT:-$(cd ../Isaac-GR00T-e29d8f && pwd)}"
git -C "$GROOT_ROOT" apply --check "$PWD/commands/gr00t_trainable_checkpoint.patch" &&
  git -C "$GROOT_ROOT" apply "$PWD/commands/gr00t_trainable_checkpoint.patch"
```

- `bash commands/command_sharpa.sh train` 默认启用精简保存。训练仍加载完整模型，但定期 checkpoint 和最终模型的权重只保存 `requires_grad=True` 的参数及持久化 buffer。处理器配置、数据统计和定期 checkpoint 的优化器及训练状态仍会保留。
- 精简模式下，`--no-tune-llm` 会禁用上游默认的顶部 LLM 层微调；无需另外打 `freeze_gr00t_llm.patch`。运行 `SAVE_TRAINABLE_ONLY=0 bash commands/command_sharpa.sh train` 可恢复上游的完整保存和原训练行为。
- `open-loop` 和 `serve` 仍使用 `CHECKPOINT` 指向 `checkpoint-<step>`（也可指向最终输出目录）；不要指向里面的 `trainable_weights/`。加载时会从 `trainable_weights/base_model.json` 找到训练用的基础模型，叠加微调权重，处理器仍从 checkpoint 读取。已有的完整 checkpoint 无需转换。
- 精简 checkpoint 不是独立模型。推理机需能访问相同的基础权重；如果本地模型路径已变化，可设 `GR00T_BASE_MODEL_OVERRIDE=/absolute/path/to/same/base`。仅用它重定位相同的权重，不要换模型版本。使用 Hub 基础模型时，会记录 Transformers 提供的 commit revision（若可用）。训练恢复仍必须使用原始基础模型和精简保存模式；Sharpa 的 `train` 脚本仍要求新的输出目录。
- GR00T 的 `--save-trainable-only` 目前仅支持单 GPU，不支持按最佳评估指标另外保存 checkpoint；其他训练入口默认仍保存完整权重。
