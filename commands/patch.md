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
