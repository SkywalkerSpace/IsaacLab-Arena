#!/bin/sh
# Copyright (c) 2027, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0

set -eu

repo_root=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)

if [ -n "${PYTHON:-}" ]; then
    python_bin=$PYTHON
elif [ -x "$repo_root/.venv/bin/python" ]; then
    python_bin="$repo_root/.venv/bin/python"
else
    python_bin=python3
fi

# Keep the caller's working directory so relative --observation paths still work.
export PYTHONPATH="$repo_root${PYTHONPATH:+:$PYTHONPATH}"
exec "$python_bin" -P -m real.evaluate_sharpa_real "$@"
