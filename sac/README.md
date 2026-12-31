# Panda–Sharpa SAC-edit

This workflow freezes a task-specific GR00T N1.6 checkpoint and trains Isaac RLPT's existing SAC-edit actor/critic. It targets the Panda right arm and Sharpa hand (29 joint targets) in `sharpa_one_arm_can_sort_random`. The Arena server builds the task directly; neither it nor the learner uses RLinf.

## Run on Linux with NVIDIA GPUs

Use three separate processes. Arena uses the ready Isaac Lab 3.0 / Isaac Sim 6.2 runtime; GR00T uses the Arena-pinned N1.6 checkout and its own environment; the learner uses the `isaac-rlpt` checkout with its `zmq` extra. Each process needs to see the corresponding local checkout. Commands assume the Arena and RLPT repositories are siblings. Set these absolute paths as appropriate:

```bash
export ARENA_ROOT=/path/to/IsaacLab-Arena
export RLPT_ROOT=/path/to/isaac-rlpt
export GROOT_ROOT="$ARENA_ROOT/submodules/Isaac-GR00T"
export CHECKPOINT=/path/to/panda-sharpa-can-sort-n1.6-sft-checkpoint
export SFT_INSTRUCTION='the exact instruction used during SFT'
```

`CHECKPOINT` must contain the Panda–Sharpa weights and their original processor configuration and statistics. The general-purpose GR00T N1.6 checkpoint is not a substitute.

**1. Frozen N1.6 server** — run from the pinned GR00T checkout, using its existing uv environment:

```bash
cd "$GROOT_ROOT"
PYTHONPATH="$ARENA_ROOT${PYTHONPATH:+:$PYTHONPATH}" uv run --no-sync \
  python -m sac.gr00t_server --checkpoint "$CHECKPOINT" --port 5555
```

The server prints `reference_feature_dim` (4096 for the pinned Eagle backbone). If the reported width differs, set `GROOT_REFERENCE_FEATURE_DIM` for the learner. The server uses the normal N1.6 action sampler and decoder, and returns pooled features only when the client requests them.

**2. Arena server** — run in your ready Arena runtime (for example, Arena's `.venv/bin/python`):

```bash
cd "$ARENA_ROOT"
PYTHONPATH="$ARENA_ROOT:$RLPT_ROOT${PYTHONPATH:+:$PYTHONPATH}" .venv/bin/python \
  -m sac.env_server --port 7300 --seed 42 --instruction "$SFT_INSTRUCTION"
```

Append `--no-randomize` for fixed-layout checks. The default episode cap is 500 control steps. If you pass `--max-episode-steps`, set the same `SHARPA_MAX_EPISODE_STEPS` for the learner.

**3. RLPT learner** — use the launcher from Arena:

```bash
cd "$ARENA_ROOT"
# Check configuration without contacting either server.
ISAAC_RL_POSTTRAINING_DRYRUN=1 bash sac/train.sh

# Score the frozen reference first, with one replan per executed action.
bash sac/train.sh training.num_rollouts=0 eval.eval_base=true eval.reset_seed=1234

# Train the edit policy.
bash sac/train.sh
```

Set `RLPT_PYTHON` if the RLPT interpreter is not `$RLPT_ROOT/.venv/bin/python`. The launcher accepts Hydra overrides. It defaults to one Arena scene and local RLPT execution; do not increase the scene count with this single-scene bridge. By default training and evaluation share that scene. When comparing checkpoints, keep the layout distribution, seeds, prompt, and one-step execution fixed. By default SAC starts updating at 4,000 environment steps; a shorter run only checks collection.

## What is sent across the boundary

- The Arena server emits three RGB images, measured arm/hand state, instruction and per-joint target bounds. Its actions are normalized per joint; it converts them back to absolute radians before stepping the simulator.
- N1.6 produces its normal 16-step chunk. The learner normalizes the first set of **absolute** targets using the Sharpa controller's arm soft limits and hand hard limits, then SAC-edit learns a bounded correction. With no correction, the mapped targets match what the original controller would apply, including saturation at those limits.
- The server reports success separately from failure/timeout and returns the pre-reset terminal observation. The trainer keeps the Arena success reward (`+1` on success, `0` otherwise), so its first runs can be compared with the earlier reward setup.

Keep both servers on loopback. The simulator uses RLPT's trusted native TCP protocol, which is not meant for untrusted connections.
