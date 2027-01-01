# Copyright (c) 2027, The Isaac Lab Arena Project Developers.
# SPDX-License-Identifier: Apache-2.0

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np

from isaaclab_arena.utils.sharpa_schema import LANGUAGE_KEY

from .arm_profiles import ARM_PROFILES
from .evaluate_sharpa_real import main, synthetic_observation
from .policy_io import VIDEO_KEYS, build_observation, decode_targets


class DryRunTest(unittest.TestCase):
    def test_both_profiles(self):
        for arm, width in (("aubo_i5", 6), ("panda", 7)):
            with self.subTest(arm=arm), redirect_stdout(io.StringIO()) as stdout:
                main(["--arm", arm, "--action-chunk-length", "3"])
                report = json.loads(stdout.getvalue())
                self.assertEqual(report["hardware_commands_sent"], 0)
                self.assertEqual(
                    report["action_shapes"], {"right_arm_joints": [3, width], "right_hand_joints": [3, 22]}
                )
                self.assertEqual(
                    list(report["first_target_by_joint"]["right_arm_joints"]),
                    list(ARM_PROFILES[arm].arm_joint_names),
                )

    def test_pack_contract(self):
        profile = ARM_PROFILES["aubo_i5"]
        obs = build_observation(profile, synthetic_observation(profile), "Pick up both objects.")
        self.assertEqual(tuple(obs["video"]), VIDEO_KEYS)
        for array in obs["video"].values():
            self.assertEqual((array.shape, array.dtype), ((1, 1, 512, 512, 3), np.uint8))
        self.assertEqual(obs["state"]["right_arm_joints"].shape, (1, 1, 6))
        self.assertEqual(obs["state"]["right_hand_joints"].shape, (1, 1, 22))
        self.assertEqual(obs["language"], {LANGUAGE_KEY: [["Pick up both objects."]]})

    def test_reject_nonfinite_state_and_incomplete_cameras(self):
        profile = ARM_PROFILES["aubo_i5"]
        arrays = synthetic_observation(profile)
        arrays["right_arm_joints"][0] = np.nan
        with self.assertRaisesRegex(ValueError, "finite joint positions"):
            build_observation(profile, arrays, "Test.")
        del arrays["right_wrist"]
        with self.assertRaisesRegex(ValueError, "missing.*right_wrist"):
            build_observation(profile, arrays, "Test.")

    def test_reject_wrong_checkpoint_width_and_unaligned_horizon(self):
        profile = ARM_PROFILES["aubo_i5"]
        action = {"right_arm_joints": np.zeros((1, 5, 7)), "right_hand_joints": np.zeros((1, 5, 22))}
        with self.assertRaisesRegex(ValueError, r"expected shape \(1, T>0, 6\)"):
            decode_targets(profile, action, 3)
        action["right_arm_joints"] = np.zeros((1, 4, 6))
        with self.assertRaisesRegex(ValueError, "horizons differ"):
            decode_targets(profile, action, 3)
        action["right_arm_joints"] = np.zeros((1, 5, 6))
        action["right_arm_joints"][0, 4, 0] = np.inf
        with self.assertRaisesRegex(ValueError, "targets must be finite"):
            decode_targets(profile, action, 3)

    def test_server_requires_explicit_recorded_input_and_instruction(self):
        with redirect_stderr(io.StringIO()) as stderr, self.assertRaises(SystemExit) as exit_info:
            main(["--server"])
        self.assertEqual(exit_info.exception.code, 2)
        self.assertIn("requires both", stderr.getvalue())

    @patch("real.evaluate_sharpa_real.request_local_action")
    def test_npz_server_path_keeps_absolute_targets(self, request):
        request.return_value = {
            "right_arm_joints": np.full((1, 2, 6), 0.25),
            "right_hand_joints": np.zeros((1, 2, 22)),
        }
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()) as stdout:
            path = Path(directory) / "capture.npz"
            np.savez(path, **synthetic_observation(ARM_PROFILES["aubo_i5"]))
            main(["--observation", str(path), "--server", "--instruction", "Test."])
            report = json.loads(stdout.getvalue())
        request.assert_called_once()
        self.assertEqual(report["policy"], "gr00t")
        self.assertEqual(report["action_shapes"]["right_arm_joints"], [2, 6])
        self.assertEqual(set(report["first_target_by_joint"]["right_arm_joints"].values()), {0.25})
        self.assertEqual(report["hardware_commands_sent"], 0)


if __name__ == "__main__":
    unittest.main()
