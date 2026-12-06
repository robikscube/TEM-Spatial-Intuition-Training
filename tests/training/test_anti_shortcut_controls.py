"""Unit tests for scripts/anti_shortcut_controls.py."""
from __future__ import annotations

import copy
import math
from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import anti_shortcut_controls as asc  # noqa: E402


class AntiShortcutControlsTests(unittest.TestCase):
    def test_empirical_marginal_baseline_train_only_and_sampling(self):
        baseline = asc.EmpiricalMarginalBaseline()
        with self.assertRaises(ValueError):
            baseline.fit([[0, 1, 0]], vocab_size=5, split="validation")

        baseline.fit([[0, 0, 0, 1, 2]], vocab_size=5, smoothing=0.0, split="train")
        expected = np.array([0.6, 0.2, 0.2, 0.0, 0.0])
        np.testing.assert_allclose(baseline.probs, expected)
        expected_h = -(0.6 * math.log(0.6) + 2 * 0.2 * math.log(0.2))
        self.assertAlmostEqual(baseline.entropy_nats, expected_h)
        self.assertAlmostEqual(baseline.perplexity, math.exp(expected_h))

        pred = baseline.predict_proba(3)
        self.assertEqual(pred.shape, (3, 5))
        np.testing.assert_allclose(pred[2], expected)

        s1 = baseline.sample_matched_entropy(200, seed=42)
        s2 = baseline.sample_matched_entropy(200, seed=42)
        self.assertTrue(np.array_equal(s1, s2))
        self.assertLessEqual(set(s1.tolist()), {0, 1, 2})

    def test_persistent_within_building_cue_permutation(self):
        room_to_cue = [10, 11, 12, 13, 14, 10]
        perm1 = asc.permute_building_cues(room_to_cue, seed=123)
        perm2 = asc.permute_building_cues(room_to_cue, seed=123)
        self.assertEqual(perm1, perm2)
        self.assertNotEqual(perm1, tuple(room_to_cue))
        self.assertEqual(sorted(perm1), sorted(room_to_cue))

        nodes = [0, 2, 5, 0, 2, 1]
        cues = asc.apply_persistent_cue_permutation(nodes, perm1)
        self.assertEqual(cues[0], cues[3])
        self.assertEqual(cues[1], cues[4])
        self.assertEqual(cues, tuple(perm1[n] for n in nodes))

    def test_ablate_actions_transcript_and_sequence_immutability(self):
        public = {
            "transcript": [
                {"cue": 4, "outbound_action": 2},
                {"cue": 9, "outbound_action": 1},
                {"cue": 4, "outbound_action": 4},
                {"cue": 15, "outbound_action": 0},
            ],
            "meta": {"id": "ep-1"},
        }
        snapshot = copy.deepcopy(public)

        zeroed = asc.ablate_actions_transcript(public, mode="zero")
        self.assertEqual(public, snapshot)
        self.assertEqual([e["cue"] for e in zeroed["transcript"]], [4, 9, 4, 15])
        self.assertEqual([e["outbound_action"] for e in zeroed["transcript"]], [0, 0, 0, 0])

        shuffled = asc.ablate_actions_transcript(public, mode="shuffled", seed=99)
        self.assertEqual(public, snapshot)
        self.assertEqual([e["cue"] for e in shuffled["transcript"]], [4, 9, 4, 15])
        orig_actions = [e["outbound_action"] for e in public["transcript"]]
        shuf_actions = [e["outbound_action"] for e in shuffled["transcript"]]
        self.assertEqual(sorted(shuf_actions), sorted(orig_actions))
        self.assertNotEqual(shuf_actions, orig_actions)

        raw_tuple = (1, 2, 3, 4)
        self.assertEqual(
            asc.ablate_actions_transcript(raw_tuple, mode="zero", stay_action=0),
            (0, 0, 0, 0),
        )
        raw_shuf = asc.ablate_actions_transcript(raw_tuple, mode="shuffled", seed=7)
        self.assertIsInstance(raw_shuf, tuple)
        self.assertEqual(sorted(raw_shuf), sorted(raw_tuple))
        self.assertNotEqual(raw_shuf, raw_tuple)

        raw_list = [1, 2, 3, 4]
        raw_list_shuf = asc.ablate_actions_transcript(raw_list, mode="shuffled", seed=7)
        self.assertIsInstance(raw_list_shuf, list)
        self.assertEqual(sorted(raw_list_shuf), sorted(raw_list))
        self.assertNotEqual(raw_list_shuf, raw_list)

    def test_first_order_markov_baseline_and_strict_causal_episode_local(self):
        markov = asc.FirstOrderMarkovBaseline()
        with self.assertRaises(ValueError):
            markov.fit([([0, 1], [2, 0])], vocab_size=4, split="test")

        episodes = [
            ([0, 1, 2, 0], [2, 3, 1, 0]),
            ([0, 1, 2, 0], [2, 3, 1, 0]),
            ([0, 3, 2, 0], [5, 1, 1, 0]),
        ]
        markov.fit(episodes, vocab_size=4, smoothing=1e-3, split="train")

        p_a2 = markov.predict_proba(0, 2, use_action=True)
        p_a5 = markov.predict_proba(0, 5, use_action=True)
        self.assertEqual(int(np.argmax(p_a2)), 1)
        self.assertEqual(int(np.argmax(p_a5)), 3)
        self.assertAlmostEqual(float(p_a2.sum()), 1.0)

        p_blind = markov.predict_proba(0, 5, use_action=False)
        self.assertEqual(int(np.argmax(p_blind)), 1)

        p_unseen = markov.predict_proba(0, 99, use_action=True)
        np.testing.assert_allclose(p_unseen, p_blind)

        cues_a = [0, 1, 0, 2]
        cues_b = [0, 1, 0, 3]
        acts = [2, 1, 2, 0]
        pred_a = asc.FirstOrderMarkovBaseline.predict_episode_local(
            cues_a, acts, vocab_size=4, smoothing=1e-3, use_action=True
        )
        pred_b = asc.FirstOrderMarkovBaseline.predict_episode_local(
            cues_b, acts, vocab_size=4, smoothing=1e-3, use_action=True
        )
        np.testing.assert_allclose(pred_a, pred_b)
        self.assertEqual(int(np.argmax(pred_a[3])), 1)
        np.testing.assert_allclose(pred_a[0], np.full(4, 0.25))

    def test_score_predictions_metrics(self):
        probs = np.array([
            [0.8, 0.2, 0.0],
            [0.1, 0.3, 0.6],
        ])
        targets = [0, 1]
        summary = asc.score_predictions(probs, targets)
        self.assertEqual(summary["count"], 2)
        self.assertAlmostEqual(summary["top1"], 0.5)
        expected_nll = 0.5 * (-math.log(0.8) - math.log(0.3))
        self.assertAlmostEqual(summary["mean_nll"], expected_nll)
        brier_0 = (0.8 - 1.0) ** 2 + 0.2 ** 2 + 0.0 ** 2
        brier_1 = 0.1 ** 2 + (0.3 - 1.0) ** 2 + 0.6 ** 2
        self.assertAlmostEqual(summary["mean_brier"], 0.5 * (brier_0 + brier_1))


if __name__ == "__main__":
    unittest.main()
