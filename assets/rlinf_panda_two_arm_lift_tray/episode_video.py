# Copyright (c) 2026, The Isaac Lab Arena Project Developers (https://github.com/isaac-sim/IsaacLab-Arena/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: Apache-2.0

"""Record independent episode clips from same-step autoreset observations."""

import gzip
import tempfile
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


class _Clip:
    def __init__(self, first_frame: np.ndarray):
        # Spill long clips to anonymous temporary files; unfinished episodes never produce MP4s.
        self._spool = tempfile.SpooledTemporaryFile(max_size=2**20)
        self._stream = gzip.GzipFile(fileobj=self._spool, mode="wb", compresslevel=1)
        self._shape = first_frame.shape
        self._frame_bytes = first_frame.nbytes
        self.append(first_frame)

    def append(self, frame: np.ndarray) -> None:
        self._stream.write(frame.tobytes())

    def save(self, path: Path, fps: int) -> None:
        self._stream.close()
        self._spool.seek(0)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".mp4", prefix=".encoding-", delete=False) as tmp:
            pending = Path(tmp.name)
        try:
            with gzip.GzipFile(fileobj=self._spool, mode="rb") as stream, imageio.get_writer(pending, fps=fps) as writer:
                while data := stream.read(self._frame_bytes):
                    writer.append_data(np.frombuffer(data, dtype=np.uint8).reshape(self._shape))
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
            self.close()

    def close(self) -> None:
        self._stream.close()
        self._spool.close()


class EpisodeVideoRecorder:
    """Write one MP4 per finished environment episode, without advancing the simulator."""

    def __init__(self, directory: Path, num_envs: int, fps: int):
        self._directory = directory
        self._fps = fps
        self._clips = [None] * num_envs
        self._episode_numbers = [0] * num_envs

    def reset(self, frames: np.ndarray) -> None:
        """Discard incomplete clips on explicit reset and start from the reset frames."""
        self.close()
        for index, frame in enumerate(frames):
            self._clips[index] = _Clip(frame)

    def step(
        self,
        frames: np.ndarray,
        terminal_frames: np.ndarray | None,
        done: np.ndarray,
        success: np.ndarray | None,
    ) -> None:
        """Save completed clips with their evaluation outcome and start the next on the reset frame."""
        for index, (frame, finished) in enumerate(zip(frames, done, strict=True)):
            clip = self._clips[index]
            if finished:
                assert terminal_frames is not None and success is not None
                clip.append(terminal_frames[index])
                number = self._episode_numbers[index]
                outcome = "success" if success[index] else "failure"
                clip.save(self._directory / f"env_{index:03d}" / f"episode_{number:05d}_{outcome}.mp4", self._fps)
                self._episode_numbers[index] += 1
                self._clips[index] = _Clip(frame)
            else:
                clip.append(frame)

    def close(self) -> None:
        """Discard unfinished clips."""
        for index, clip in enumerate(self._clips):
            if clip is not None:
                clip.close()
                self._clips[index] = None
