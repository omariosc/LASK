"""Purely synthetic checks. No patient, participant or test data required."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from lask_tools import Cohort, Keyframes, evaluate, folds, verify
from lask_tools.cli import load
from lask_tools.metrics import match, pose_error


class Metrics(unittest.TestCase):
    def test_sign(self):
        self.assertEqual(
            pose_error([0, 0, 0, 1, 0, 0, 0], [3, 4, 0, -1, 0, 0, 0]), (5, 0)
        )
        self.assertEqual(
            pose_error([0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 1, 0, 0]), (0, 180)
        )

    def test_nonfinite(self):
        with self.assertRaises(ValueError):
            pose_error([float("nan")] * 7, [0] * 7)
        with self.assertRaises(ValueError):
            pose_error([0] * 7, [0] * 7)

    def test_group(self):
        def rec(group, x):
            return {
                "group": group,
                "left": {"0": [x, 0, 0, 1, 0, 0, 0]},
                "right": {"0": [x, 0, 0, 1, 0, 0, 0]},
            }

        a = {k: rec(k[0], 0) for k in ["a", "aa", "b"]}
        b = {**a, "b": rec("b", 4)}
        self.assertEqual(evaluate("pose", a, b)["translation_mm"], 2)
        del b["b"]
        with self.assertRaises(ValueError):
            evaluate("pose", a, b)

    def test_overlap_and_sides(self):
        ref = {"a": {"left": [[0, 4, "grasp"]], "right": [[1, 2, "reach"]]}}
        pred = {"a": {"left": [[0, 2, "grasp"], [2, 4, "grasp"]], "right": []}}
        result = evaluate("gestures", ref, pred)
        self.assertEqual(result["classes"]["grasp"]["fp"], 1)
        self.assertAlmostEqual(result["macro_f1"], 1 / 3)
        with self.assertRaises(ValueError):
            evaluate(
                "gestures",
                ref,
                {"a": {"left": [[1, 3, "reach"], [2, 4, "grasp"]], "right": []}},
            )

    def test_optimal_matching(self):
        self.assertEqual(set(match([[0.9, 0.55], [0.6, 0]], 0.5)), {(0, 1), (1, 0)})

    def test_graph(self):
        def graph(id_, pixels):
            return {
                "f": {
                    "shape": [3, 4],
                    "nodes": {
                        id_: {"class": "grasper", "pixels": pixels},
                        "p": {"class": "peg", "pixels": [5]},
                    },
                    "edges": [[id_, "holds", "p"]],
                }
            }

        ref = graph("u", [1, 2])
        self.assertEqual(evaluate("graph", ref, graph("v", [1, 2]))["macro_f1"], 1)
        self.assertEqual(evaluate("graph", ref, graph("v", [3]))["macro_f1"], 0)
        bad = graph("u", [1])
        bad["f"]["edges"] = [["p", "holds", "u"]]
        with self.assertRaises(ValueError):
            evaluate("graph", ref, bad)

    def test_skill(self):
        s = evaluate("skill", {"a": 1.5, "b": 4.5}, {"a": 2, "b": 5})
        self.assertEqual((s["qwk"], s["mae"]), (1, 0.5))
        self.assertIsNone(evaluate("skill", {"a": 2}, {"a": 2})["qwk"])
        with self.assertRaises(ValueError):
            evaluate("skill", {"a": 1.5}, {"a": True})

    def test_groups(self):
        self.assertEqual(dict(folds({"a": "x", "b": "x", "c": "z"}))["a"], ["c"])
        with self.assertRaises(ValueError):
            list(folds({"a": "", "b": "ok"}))

    def test_examples(self):
        root = Path(__file__).parents[1] / "examples"
        for key in ("graph", "pose", "gestures", "skill"):
            evaluate(
                key, load(root / (key + ".ref.json")), load(root / (key + ".pred.json"))
            )


class Reader(unittest.TestCase):
    def test_ambiguous_keys(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "k.npz"
            data = {"frame_idx": [0, 0]}
            for t in ["tool1_", "tool2_"]:
                for k in ("ee_tip", "ee_left", "ee_right", "joint"):
                    data[t + k] = np.zeros((2, 2))
                data[t + "mask_points"] = np.ones((4, 2))
                data[t + "mask_offsets"] = [0, 0, 4]
                data[t + "vis_mask"] = [-1, 1]
            np.savez(f, **data)
            k = Keyframes(f)
            with self.assertRaises(ValueError):
                k.tool(0, "tool1")
            self.assertEqual(k.tool_at(0, "tool2")["visibility"], -1)
            self.assertEqual(len(k.tool_at(1, "tool1")["polygon"]), 4)
            data["tool1_mask_offsets"] = [0, 5, 4]
            np.savez(f, **data)
            with self.assertRaises(ValueError):
                Keyframes(f)

    def test_csv(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d) / "DatasetC_6DOF_test"
            root.mkdir()
            keys = [
                t + "_" + k
                for t in ("fenestrated", "curved")
                for k in ("px", "py", "pz", "q0", "q1", "q2", "q3")
            ]
            (root / (root.name + "_kinematics.csv")).write_text(
                "trial_id,frame,time_ms,"
                + ",".join(keys)
                + "\na,0,1250"
                + ",1,2,3,1,0,0,0" * 2
                + "\n"
            )
            data = Cohort(root).sample("a", 0)
            self.assertEqual(data.seconds, 1.25)
            self.assertIsNone(data.tools["curved"].jaw_signal)
            self.assertTrue(data.tools["curved"].usable)

    def test_duplicate_json_and_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "DatasetB_BAPES_val.zip"
            f.write_text('{"k":0,"k":1}')
            with self.assertRaises(ValueError):
                load(f)
            with self.assertRaises(ValueError):
                verify(f)
