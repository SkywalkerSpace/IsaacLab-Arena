# Sharpa dry-run

Run from the Arena repository root with a Python interpreter that has NumPy. This uses Arena's simulator-independent joint schema; it does not start Isaac Sim, open a camera or robot, or send any hardware commands.

```bash
sh real/run_dry_run.sh --arm aubo_i5 --action-chunk-length 4
sh real/run_dry_run.sh --arm panda --action-chunk-length 4
python -m unittest real.test_dry_run
```

The launcher forwards all CLI flags and defaults to Aubo i5 with the mock policy. It uses `PYTHON` if set, then the repository's `.venv/bin/python` if present, otherwise `python3`. To see all options, run `sh real/run_dry_run.sh --help`.

The default mock policy echoes the synthetic joint positions as a 16-step chunk before truncation. The JSON report gives the arm and hand horizons and the first absolute target by joint name. Expected per-group widths are Aubo i5 `6 + 22` and Panda `7 + 22`.

## Dry-run against an existing GR00T server

Use a Python environment with the GR00T client and dependencies installed. Start the matching Sharpa checkpoint separately with the existing `serve` workflow. From the Arena root, using that interpreter:

```bash
python -m real.evaluate_sharpa_real --arm aubo_i5 --server --port 5555 \
  --observation capture.npz --instruction 'Pick up both objects with the right hand and place them in the tray.'
```

The input is one already-preprocessed, synchronized observation in an NPZ archive (`allow_pickle=False`):

| Key | Array |
| --- | --- |
| `ego_view`, `right_wrist`, `front_view` | One `uint8` RGB frame each, `(512, 512, 3)` |
| `right_arm_joints` | `(6,)` for Aubo i5 or `(7,)` for Panda, in canonical model joint order |
| `right_hand_joints` | `(22,)`, in canonical Sharpa joint order |

Without `--server`, the same `--observation` option validates an NPZ offline. With `--server` this sends one observation to `127.0.0.1` and checks one action reply; it does not execute trajectories. A matching modality key set and joint width do not prove the checkpoint is the right one for the task.

## Where to add hardware later

`arm_profiles.py` binds a CLI arm name to the model joint layout. `drivers.py` holds the separate arm/hand interfaces and empty registration slots; the dry-run never imports these. Future SDK adapters belong behind those interfaces, with verified controller-name mapping, sign, zero and unit conversions. A future execution entry point also needs timestamp checks, hardware limits and watchdog, and an operator-approved stop/reset procedure. No such behavior is implemented here.
