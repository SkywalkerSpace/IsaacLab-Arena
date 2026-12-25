# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from episode_video import EpisodeVideoRecorder


def _frames(*values):
    return np.stack([np.full((2, 2, 3), value, dtype=np.uint8) for value in values])


class _FakeWriter:
    def __init__(self, path, *, fps):
        self._out = path.open("wb")

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self._out.close()

    def append_data(self, frame):
        self._out.write(bytes([frame[0, 0, 0]]))


class EpisodeVideoTest(unittest.TestCase):
    def test_parallel_episodes_use_own_reset_and_terminal_frames(self):
        with tempfile.TemporaryDirectory() as temp, patch("episode_video.imageio.get_writer", _FakeWriter):
            root = Path(temp)
            recorder = EpisodeVideoRecorder(root, num_envs=2, fps=50)
            recorder.reset(_frames(10, 20))
            recorder.step(_frames(11, 21), None, np.array([False, False]), None)
            self.assertEqual(list(root.rglob("*.mp4")), [])
            recorder.step(_frames(30, 22), _frames(12, 99), np.array([True, False]), np.array([True, False]))
            recorder.step(_frames(31, 40), _frames(99, 23), np.array([False, True]), np.array([False, False]))
            recorder.step(_frames(50, 41), _frames(32, 99), np.array([True, False]), np.array([False, False]))
            recorder.close()

            saved = {str(path.relative_to(root)): list(path.read_bytes()) for path in root.rglob("*.mp4")}
            self.assertEqual(
                saved,
                {
                    "env_000/episode_00000_success.mp4": [10, 11, 12],
                    "env_000/episode_00001_failure.mp4": [30, 31, 32],
                    "env_001/episode_00000_failure.mp4": [20, 21, 22, 23],
                },
            )
