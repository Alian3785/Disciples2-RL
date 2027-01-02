"""CPU checks for March's PPO profile. Run from the repository root."""
from __future__ import annotations

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest

os.environ["JAX_PLATFORMS"] = "cpu"

import numpy as np

from jax_profile import Summary, ix, parse_args
from profile_spec import build, MAPS, METRICS, action_names, march
from numbergrid_config import make_config


class ProfileContract(unittest.TestCase):
    def test_maps(self):
        for name in MAPS:
            with self.subTest(name=name):
                spec = build(name, 42)
                self.assertIn("#define CUDA_PROFILE 1", spec.source)
                self.assertIn("agent.step->draw", spec.source)
                start = march.board.start_metadata()
                json.dumps([start, march.board.target_metadata(), spec.constants], allow_nan=False)
                self.assertEqual(list(action_names(spec.game_map)), spec.actions[:spec.reference_actions])
                self.assertEqual(len(set(spec.actions)), len(spec.actions))
                self.assertLess(len(spec.actions), 65536)
                self.assertIn("skill_leadership", spec.actions[spec.reference_actions:])
                offset = 0
                for field, (begin, size) in spec.layout.items():
                    self.assertEqual(offset, begin, field)
                    self.assertEqual(spec.constants["O_"+field.upper()], begin)
                    offset += size
                self.assertEqual(offset, spec.size)
                self.assertEqual(spec.layout["grid"][1], spec.game_map["size"]**2)
                self.assertEqual(tuple(start["at_yx"]), tuple(spec.game_map["agent_position"]))
                self.assertEqual((march.MAX_DAYS, march.LIMIT), (300, 5000))
                self.assertEqual(spec.constants["R_VACANCY"], .05)
                self.assertEqual(spec.constants["R_TIMEOUT"], -8.)
                if name == march.SALTY:
                    self.assertEqual((start["key"], start["level"]), ("duke", 4))
                    self.assertEqual([spec.constants[k] for k in ("R_TRACKED", "R_KEY", "R_WIN")],
                                     [100., 100., 102.])
                else:
                    self.assertEqual(len(march.board.CONTROL), 1)
                    self.assertEqual(march.PLANTERS, "none")
                    self.assertEqual(spec.constants["PROFILE_GOALS"].bit_count(), 3)
                    self.assertEqual(spec.constants["R_WIN"], 0.)
                cfg = make_config(None, seed=42, map_config=spec.game_map, training_seconds=600.)
                self.assertEqual(cfg.arch.num_envs * cfg.system.rollout_length, 25000)
                self.assertEqual((cfg.system.epochs, cfg.system.num_minibatches), (4, 10))
                self.assertTrue(cfg.system.standardize_advantages)
                self.assertFalse(cfg.system.normalize_observations)

    def test_prince_uses_native_source(self):
        # A dormant profile hook would invalidate signatures on native replays.
        from prince_cuda import config, program

        self.assertEqual(config().MISSION, 7)
        source = program()
        self.assertNotIn("CUDA_PROFILE", source)
        self.assertNotIn("agent.step->", source)
        self.assertIn("EXPORT void prince_games(", source)

    def test_progress(self):
        log = []
        recorder = type("Tracker", (), {"log": staticmethod(log.append)})()
        s = Summary()
        rows = np.zeros((125, len(METRICS)), np.float32)
        rows[1:, ix("personal")] = np.arange(124)
        rows[0, ix("personal")] = 900  # unfinished
        rows[1:, ix("done")] = 1
        rows[1:21, ix("lost")] = 1
        rows[55, ix("win")] = 1
        rows[70, ix("key")] = 1
        s.add(rows, {"loss": .1}, 2.5)
        s.log(recorder)
        r = s.result()
        self.assertEqual(r["first"]["win"]["step"], 56)
        self.assertEqual(r["first"]["key"]["step"], 71)
        self.assertEqual((r["episodes"], r["wins"]), (124, 1))
        self.assertEqual(r["maxima"]["personal"], 123.)
        self.assertEqual(r["recent"]["personal"], 73.5)
        self.assertEqual(log[-1]["campaign/window/timeout_rate"], 103/124)
        self.assertEqual(log[-1]["performance/steps_per_second"], 50.)
        s.add(rows[0:2], {"loss": .2}, .5)
        s.log(recorder)
        self.assertEqual(log[-1]["campaign/window/episodes"], 1)
        self.assertEqual(log[-1]["campaign/window/defeat_rate"], 1.)
        self.assertEqual(s.result()["episodes"], 125)

    def test_invalid_steps(self):
        rows = np.zeros((4, len(METRICS)), np.float32)
        with self.assertRaises(FloatingPointError):
            Summary().add(rows, {"loss": float("nan")}, .1)
        rows[3, ix("error")] = 11
        with self.assertRaisesRegex(RuntimeError, "at step 4"):
            Summary().add(rows, {}, .1)

    def test_output_protection(self):
        with tempfile.TemporaryDirectory() as output, contextlib.redirect_stderr(io.StringIO()):
            args = ["--map", march.CHARMED, "--output", output]
            self.assertEqual(parse_args(args).seconds, 600.)
            with self.assertRaises(SystemExit):
                parse_args(["--map", "the_prince_of_hell", "--output", output])
            for value in ("0", "-1", "nan", "inf"):
                with self.assertRaises(SystemExit):
                    parse_args([*args, "--seconds", value])
            with self.assertRaises(SystemExit):
                parse_args([*args, "--summary-interval", "0"])
            (Path(output)/"prior").touch()
            with self.assertRaises(SystemExit):
                parse_args(args)


if __name__ == "__main__":
    unittest.main()
