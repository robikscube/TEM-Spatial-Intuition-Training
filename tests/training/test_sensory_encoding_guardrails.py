"""Unit tests for scripts/sensory_encoding_guardrails.py."""
from __future__ import annotations

from pathlib import Path
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "scripts"
UPSTREAM = ROOT / "research" / "reference" / "torch_tem"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import sensory_encoding_guardrails as seg  # noqa: E402


class SensoryEncodingGuardrailsTests(unittest.TestCase):
    def test_upstream_two_hot_pairs_matches_torch_tem_contract(self):
        pairs = seg.upstream_two_hot_pairs(10)
        self.assertEqual(len(pairs), 45)
        self.assertEqual(len(set(pairs)), 45)
        self.assertEqual(pairs[:4], ((8, 9), (7, 9), (7, 8), (6, 9)))
        self.assertEqual(pairs[-1], (0, 1))

        try:
            import torch  # noqa: F401
        except ImportError:
            return

        if str(UPSTREAM) not in sys.path:
            sys.path.insert(0, str(UPSTREAM))
        try:
            import parameters as upstream_parameters  # type: ignore
        finally:
            if str(UPSTREAM) in sys.path:
                sys.path.remove(str(UPSTREAM))

        upstream_table = upstream_parameters.parameters()["two_hot_table"]
        self.assertEqual(len(upstream_table), 45)
        upstream_pairs = tuple(
            tuple(int(i) for i in row.nonzero(as_tuple=False).flatten().tolist())
            for row in upstream_table
        )
        self.assertEqual(pairs, upstream_pairs)

    def test_sequential_bug_vs_balanced_subset(self):
        seq3 = seg.channel_collision_stats([0, 1, 2], n_channels=10)
        self.assertAlmostEqual(seq3["collision_rate"], 1.0)
        self.assertEqual(seq3["dead_channels"], 7)

        seq10 = seg.channel_collision_stats(list(range(10)), n_channels=10)
        self.assertEqual(seq10["dead_channels"], 5)
        self.assertEqual(seq10["channel_loads"][:5], [0, 0, 0, 0, 0])

        bal5 = seg.channel_collision_stats(seg.balanced_two_hot_indices(5, 10), n_channels=10)
        self.assertEqual(bal5["colliding_pairs"], 0)
        self.assertEqual(bal5["collision_rate"], 0.0)
        self.assertEqual(bal5["dead_channels"], 0)
        self.assertAlmostEqual(bal5["mean_fn_cosine"], 0.0)

        for k in range(1, 46):
            bal_ids = seg.balanced_two_hot_indices(k, 10)
            self.assertEqual(len(bal_ids), k)
            stats = seg.channel_collision_stats(bal_ids, n_channels=10)
            self.assertLessEqual(stats["load_max"] - stats["load_min"], 1)
            if k >= 5:
                self.assertEqual(stats["dead_channels"], 0)
            if 2 <= k <= 43:
                seq_stats = seg.channel_collision_stats(list(range(k)), n_channels=10)
                self.assertLess(stats["colliding_pairs"], seq_stats["colliding_pairs"])
            elif k == 44:
                seq_stats = seg.channel_collision_stats(list(range(k)), n_channels=10)
                self.assertEqual(stats["colliding_pairs"], 344)
                self.assertEqual(seq_stats["colliding_pairs"], 344)

    def test_balanced_cue_remapper_roundtrip_and_errors(self):
        remapper = seg.BalancedCueRemapper(vocab_k=12, n_channels=10)
        seq = [0, 5, 11, 5, 0]
        encoded = remapper.encode_sequence(seq)
        self.assertEqual(remapper.decode_sequence(encoded), tuple(seq))
        self.assertEqual(len(set(encoded)), 3)

        stats = remapper.stats()
        self.assertEqual(stats["k"], 12)
        self.assertLessEqual(stats["load_max"] - stats["load_min"], 1)

        with self.assertRaises(ValueError):
            remapper.encode(-1)
        with self.assertRaises(ValueError):
            remapper.encode(12)
        unmapped = next(i for i in range(45) if i not in remapper.upstream_to_logical)
        with self.assertRaises(ValueError):
            remapper.decode(unmapped)

    def test_marginalize_factored_probs_3x3x3_embedded_and_batched(self):
        p_topo = np.array([0.2, 0.5, 0.3])
        p_geom = np.array([0.1, 0.6, 0.3])
        p_exp = np.array([0.7, 0.2, 0.1])
        joint_27 = np.einsum("i,j,k->ijk", p_topo, p_geom, p_exp).reshape(-1)

        active = seg.balanced_two_hot_indices(27, 10)
        probs_45 = np.zeros((2, 3, 45), dtype=np.float64)
        probs_45[..., list(active)] = 0.8 * joint_27
        inactive = [i for i in range(45) if i not in set(active)]
        probs_45[..., inactive[0]] = 0.2

        m_topo, m_geom, m_exp = seg.marginalize_factored_probs(
            probs_45, (3, 3, 3), active_indices=active
        )
        self.assertEqual(m_topo.shape, (2, 3, 3))
        np.testing.assert_allclose(m_topo[1, 2], p_topo, atol=1e-12)
        np.testing.assert_allclose(m_geom[0, 1], p_geom, atol=1e-12)
        np.testing.assert_allclose(m_exp[1, 0], p_exp, atol=1e-12)

        m1, m2, m3 = seg.marginalize_factored_probs(joint_27, (3, 3, 3))
        np.testing.assert_allclose(m1, p_topo, atol=1e-12)
        np.testing.assert_allclose(m2, p_geom, atol=1e-12)
        np.testing.assert_allclose(m3, p_exp, atol=1e-12)

        with self.assertRaises(ValueError):
            seg.marginalize_factored_probs(np.zeros(45), (3, 3, 3), active_indices=active)

    def test_train_only_quantile_binner(self):
        binner = seg.TrainOnlyQuantileBinner()
        with self.assertRaises(ValueError):
            binner.fit([1.0, 2.0, 3.0], split="validation", n_bins=3, feature_name="area")
        with self.assertRaises(ValueError):
            binner.fit([1.0, 2.0, 3.0], split="test", n_bins=3, feature_name="area")

        train_vals = np.concatenate([np.linspace(1.0, 2.0, 80), np.linspace(10.0, 50.0, 20)])
        binner.fit(train_vals, split="train", n_bins=4, feature_name="room_area")
        self.assertTrue(binner.is_fitted)
        digest1 = binner.sha256

        with self.assertRaises(RuntimeError):
            binner.fit(train_vals, split="train", n_bins=4, feature_name="room_area")

        train_bins = binner.transform(train_vals)
        self.assertEqual(set(train_bins.tolist()), {0, 1, 2, 3})
        counts = [int(np.sum(train_bins == b)) for b in range(4)]
        for c in counts:
            self.assertGreaterEqual(c, 20)
            self.assertLessEqual(c, 30)

        binner2 = seg.TrainOnlyQuantileBinner().fit(
            train_vals, split="train", n_bins=4, feature_name="room_area"
        )
        self.assertEqual(binner2.sha256, digest1)
        self.assertEqual(binner.to_dict()["fit_split"], "train")

        tied = [0.0, 0.0, 0.0, 0.0, 1.0, 2.0]
        tied_binner = seg.TrainOnlyQuantileBinner().fit(
            tied, split="train", n_bins=3, feature_name="ties"
        )
        self.assertEqual(tied_binner.to_dict()["effective_bins"], 2)
        self.assertEqual(set(tied_binner.transform(tied).tolist()), {0, 1})

    def test_aliasing_diagnostics_unique_vs_aliased(self):
        b_unique = [0, 1, 2, 3, 4, 5, 6, 7]
        b_aliased = [0, 0, 1, 1, 2, 2, 3, 3]
        diag = seg.aliasing_diagnostics([b_unique, b_aliased], vocab_size=45)

        self.assertEqual(diag["num_buildings"], 2)
        self.assertEqual(diag["total_rooms"], 16)
        self.assertEqual(diag["corpus_support"], 8)

        u_stats, a_stats = diag["per_building"]
        self.assertAlmostEqual(u_stats["avg_multiplicity"], 1.0)
        self.assertAlmostEqual(u_stats["within_building_perplexity"], 8.0)
        self.assertAlmostEqual(u_stats["aliased_room_fraction"], 0.0)

        self.assertAlmostEqual(a_stats["avg_multiplicity"], 2.0)
        self.assertEqual(a_stats["max_multiplicity"], 2)
        self.assertAlmostEqual(a_stats["within_building_perplexity"], 4.0)
        self.assertAlmostEqual(a_stats["aliased_room_fraction"], 1.0)

    def test_validate_local_sensory_schema_blocks_space_syntax_and_lookahead(self):
        local_ok = [
            "room_area_bin",
            "aspect_ratio_bin",
            "enclosure_mode",
            "daylight_aperture_bin",
            "tectonic_object_id",
        ]
        res = seg.validate_local_sensory_schema(local_ok)
        self.assertTrue(res["valid"])
        self.assertEqual(res["feature_count"], len(local_ok))

        for bad_feature in (
            "exterior_depth",
            "Global Integration",
            "hillier_ring_status",
            "c_space",
            "control_value",
            "cv_1hop",
            "neighbor_degree",
            "betweenness",
        ):
            with self.assertRaisesRegex(ValueError, "banned"):
                seg.validate_local_sensory_schema(["room_area_bin", bad_feature])

        with self.assertRaisesRegex(ValueError, "allowlist"):
            seg.validate_local_sensory_schema(
                ["room_area_bin", "mystery_feature"],
                allowed_features={"room_area_bin"},
            )

    def test_validate_cue_assignment_and_whole_building_splits(self):
        with self.assertRaises(ValueError):
            seg.validate_cue_assignment([0, 0, 1, 2], n_nodes=4, allow_repetition=False)

        ok_rep = seg.validate_cue_assignment(
            [0, 0, 1, 2], n_nodes=4, allow_repetition=True, max_multiplicity=2
        )
        self.assertEqual(ok_rep["max_multiplicity"], 2)
        self.assertAlmostEqual(ok_rep["avg_multiplicity"], 4 / 3)

        with self.assertRaises(ValueError):
            seg.validate_cue_assignment(
                [0, 0, 0, 1], n_nodes=4, allow_repetition=True, max_multiplicity=2
            )

        clean_records = [
            {"building_id": "b1", "template_id": "t1", "split": "train"},
            {"building_id": "b2", "template_id": "t2", "split": "validation"},
            {"building_id": "b3", "template_id": "t3", "split": "test"},
        ]
        split_res = seg.validate_whole_building_splits(clean_records, template_key="template_id")
        self.assertTrue(split_res["valid"])

        leaky_building = clean_records + [
            {"building_id": "b1", "template_id": "t4", "split": "test"},
        ]
        with self.assertRaisesRegex(ValueError, "whole-building split leak"):
            seg.validate_whole_building_splits(leaky_building)

        leaky_template = clean_records + [
            {"building_id": "b4", "template_id": "t1", "split": "validation"},
        ]
        with self.assertRaisesRegex(ValueError, "plan-template split leak"):
            seg.validate_whole_building_splits(leaky_template, template_key="template_id")


if __name__ == "__main__":
    unittest.main()
