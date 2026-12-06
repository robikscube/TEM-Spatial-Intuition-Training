"""Sensory encoding, perceptual aliasing, and leakage guardrails for TEM.

This module provides opt-in, cue-implementation-agnostic guardrails for
architectural-cue and spatial-recall experiments without altering existing
training scripts or upstream ``torch_tem`` source files.

Implemented guardrails:
1. Balanced minimum-channel-load two-hot subsets of upstream ``two_hot_table``
   plus channel collision/orthogonality diagnostics and post-hoc marginalization
   of joint factored vocabularies (no upstream model fork required).
2. Train-only quantile binning (prevents split leakage on skewed metrics).
3. Corpus-level and within-building perceptual aliasing diagnostics.
4. Fail-closed validation banning global Space Syntax metrics and 1-hop
   Control Value lookahead features from sensory inputs ``x``.
5. Opt-in cue-assignment repetition validation and whole-building/template
   split-leakage verification.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re
from typing import Any, Sequence

import numpy as np


VALID_SPLITS = ("train", "validation", "test")

# Normalized canonical tokens for global Space Syntax metrics and 1-hop
# neighborhood lookahead features that must never enter sensory observations x.
BANNED_NONLOCAL_FEATURES: frozenset[str] = frozenset({
    "exterior_depth",
    "step_depth",
    "mean_depth",
    "total_depth",
    "relative_asymmetry",
    "real_relative_asymmetry",
    "global_integration",
    "local_integration",
    "integration",
    "hillier_space_type",
    "hillier_ring_status",
    "ring_status",
    "a_space",
    "b_space",
    "c_space",
    "d_space",
    "abcd_type",
    "control_value",
    "cv_1hop",
    "one_hop_control_value",
    "betweenness",
    "choice",
    "closeness",
    "eigenvector_centrality",
    "shortest_path_depth",
    "eccentricity",
    "neighbor_degree",
    "neighbour_degree",
    "lookahead",
})

_BANNED_SUBSTRINGS: tuple[str, ...] = (
    "exterior_depth",
    "step_depth",
    "mean_depth",
    "global_integration",
    "local_integration",
    "hillier",
    "ring_status",
    "control_value",
    "cv_1hop",
    "shortest_path_depth",
    "neighbor_degree",
    "neighbour_degree",
    "lookahead",
)


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _canonical_json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def _entropy_and_perplexity(counts: Sequence[int]) -> tuple[float, float]:
    total = sum(counts)
    if total <= 0:
        raise ValueError("counts must sum to a positive integer")
    probs = [c / total for c in counts if c > 0]
    entropy = -math.fsum(p * math.log(p) for p in probs)
    if abs(entropy) < 1e-15:
        entropy = 0.0
    return entropy, math.exp(entropy)


def _normalize_feature_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError("feature names must be non-empty strings")
    normalized = re.sub(r"[^a-z0-9]+", "_", name.strip().lower()).strip("_")
    if not normalized:
        raise ValueError(f"feature name {name!r} has no alphanumeric characters")
    return normalized


# ------------------------------------------------ balanced two-hot encoding


def upstream_two_hot_pairs(n_channels: int = 10) -> tuple[tuple[int, int], ...]:
    """Return exact active channel pairs matching ``torch_tem/parameters.py``.

    Replicates the swap loop in ``research/reference/torch_tem/parameters.py``
    (lines 188-204) without importing torch or modifying upstream code.
    """
    if not _is_strict_int(n_channels) or n_channels < 2:
        raise ValueError("n_channels must be an integer >= 2")
    n_channels = int(n_channels)
    n_pairs = math.comb(n_channels, 2)
    table = [[0] * (n_channels - 2) + [1, 1]]
    for _ in range(1, n_pairs):
        code = table[-1].copy()
        swap = [
            index
            for index in range(len(code) - 1, -1, -1)
            if code[index : index + 2] == [0, 1]
        ][0]
        code[swap : swap + 2] = [1, 0]
        if swap + 2 < len(code) and code[swap + 2] == 1:
            code[swap + 2 :] = code[: swap + 1 : -1]
        table.append(code)
    pairs = []
    for row in table:
        active = tuple(idx for idx, bit in enumerate(row) if bit == 1)
        if len(active) != 2:
            raise RuntimeError(f"expected two-hot row, got {row!r}")
        pairs.append((active[0], active[1]))
    return tuple(pairs)


def balanced_two_hot_order(n_channels: int = 10) -> tuple[int, ...]:
    """Return upstream observation IDs ordered by 1-factorization of K_n.

    Every prefix of length ``k`` balances load across all ``n_channels`` so that
    ``max(load) - min(load) <= 1`` for every ``1 <= k <= C(n_channels, 2)``.
    """
    if not _is_strict_int(n_channels) or n_channels < 2:
        raise ValueError("n_channels must be an integer >= 2")
    n = int(n_channels)
    pairs = upstream_two_hot_pairs(n)
    pair_to_id = {pair: idx for idx, pair in enumerate(pairs)}

    m = n if n % 2 == 0 else n + 1
    fixed = m - 1
    ring = list(range(m - 1))
    ordered_ids: list[int] = []

    for _round in range(m - 1):
        round_edges: list[tuple[int, int]] = [(ring[0], fixed)]
        for offset in range(1, m // 2):
            round_edges.append((ring[offset], ring[m - 1 - offset]))
        for u, v in round_edges:
            if u < n and v < n:
                edge = (u, v) if u < v else (v, u)
                ordered_ids.append(pair_to_id[edge])
        ring = [ring[-1]] + ring[:-1]

    if len(ordered_ids) != len(pairs) or len(set(ordered_ids)) != len(pairs):
        raise RuntimeError("1-factorization failed to cover every pair exactly once")

    # Self-verify prefix load balance invariant.
    loads = [0] * n
    for obs_id in ordered_ids:
        a, b = pairs[obs_id]
        loads[a] += 1
        loads[b] += 1
        if max(loads) - min(loads) > 1:
            raise RuntimeError(f"prefix load imbalance detected: {loads}")
    return tuple(ordered_ids)


def balanced_two_hot_indices(k: int, n_channels: int = 10) -> tuple[int, ...]:
    """Return ``k`` minimum-channel-load upstream two-hot observation IDs."""
    if not _is_strict_int(n_channels) or n_channels < 2:
        raise ValueError("n_channels must be an integer >= 2")
    max_k = math.comb(int(n_channels), 2)
    if not _is_strict_int(k) or not 1 <= int(k) <= max_k:
        raise ValueError(f"k must be an integer in [1, {max_k}], got {k!r}")
    return balanced_two_hot_order(int(n_channels))[: int(k)]


def channel_collision_stats(obs_ids: Sequence[int], n_channels: int = 10) -> dict[str, Any]:
    """Measure channel load balance, pairwise collisions, and ``f_n`` cosine."""
    if not _is_strict_int(n_channels) or n_channels < 2:
        raise ValueError("n_channels must be an integer >= 2")
    n = int(n_channels)
    pairs = upstream_two_hot_pairs(n)
    max_id = len(pairs) - 1
    if not obs_ids:
        raise ValueError("obs_ids must be non-empty")
    ids = [int(x) for x in obs_ids]
    for raw, val in zip(obs_ids, ids):
        if not _is_strict_int(raw) or not 0 <= val <= max_id:
            raise ValueError(f"observation ID {raw!r} outside [0, {max_id}]")
    if len(set(ids)) != len(ids):
        raise ValueError("obs_ids must not contain duplicates")

    loads = [0] * n
    vectors = np.zeros((len(ids), n), dtype=np.float64)
    chosen_pairs = []
    for row_idx, obs_id in enumerate(ids):
        a, b = pairs[obs_id]
        loads[a] += 1
        loads[b] += 1
        vectors[row_idx, a] = 1.0
        vectors[row_idx, b] = 1.0
        chosen_pairs.append((a, b))

    # Replicate upstream Model.f_n: relu(v - mean(v)), then L2-normalize.
    centered = np.maximum(vectors - vectors.mean(axis=1, keepdims=True), 0.0)
    norms = np.linalg.norm(centered, axis=1, keepdims=True)
    if np.any(norms <= 0.0):
        raise RuntimeError("zero norm after f_n centering on two-hot vector")
    unit = centered / norms
    sim = unit @ unit.T

    k = len(ids)
    total_pairs = k * (k - 1) // 2
    colliding_pairs = 0
    cosine_sum = 0.0
    for i in range(k):
        a_i, b_i = chosen_pairs[i]
        for j in range(i + 1, k):
            a_j, b_j = chosen_pairs[j]
            if a_i == a_j or a_i == b_j or b_i == a_j or b_i == b_j:
                colliding_pairs += 1
            cosine_sum += float(sim[i, j])

    return {
        "k": k,
        "n_channels": n,
        "channel_loads": loads,
        "dead_channels": sum(1 for load in loads if load == 0),
        "load_min": min(loads),
        "load_max": max(loads),
        "total_pairs": total_pairs,
        "colliding_pairs": colliding_pairs,
        "collision_rate": colliding_pairs / total_pairs if total_pairs > 0 else 0.0,
        "mean_fn_cosine": cosine_sum / total_pairs if total_pairs > 0 else 0.0,
    }


class BalancedCueRemapper:
    """Deterministic bijection between logical cue IDs ``0..K-1`` and balanced
    upstream two-hot observation IDs.
    """

    def __init__(self, vocab_k: int, n_channels: int = 10) -> None:
        indices = balanced_two_hot_indices(vocab_k, n_channels=n_channels)
        self.vocab_k = int(vocab_k)
        self.n_channels = int(n_channels)
        self.logical_to_upstream: tuple[int, ...] = indices
        self.upstream_to_logical: dict[int, int] = {
            upstream_id: logical_id
            for logical_id, upstream_id in enumerate(indices)
        }

    def encode(self, logical_id: int) -> int:
        if not _is_strict_int(logical_id) or not 0 <= int(logical_id) < self.vocab_k:
            raise ValueError(f"logical_id {logical_id!r} outside [0, {self.vocab_k})")
        return self.logical_to_upstream[int(logical_id)]

    def decode(self, upstream_id: int) -> int:
        if not _is_strict_int(upstream_id) or int(upstream_id) not in self.upstream_to_logical:
            raise ValueError(f"upstream_id {upstream_id!r} is not mapped by this remapper")
        return self.upstream_to_logical[int(upstream_id)]

    def encode_sequence(self, seq: Sequence[int]) -> tuple[int, ...]:
        return tuple(self.encode(item) for item in seq)

    def decode_sequence(self, seq: Sequence[int]) -> tuple[int, ...]:
        return tuple(self.decode(item) for item in seq)

    def stats(self) -> dict[str, Any]:
        return channel_collision_stats(self.logical_to_upstream, n_channels=self.n_channels)


def marginalize_factored_probs(
    joint_probs: Sequence[float] | np.ndarray,
    factor_sizes: Sequence[int],
    *,
    active_indices: Sequence[int] | None = None,
) -> list[np.ndarray]:
    """Compute per-factor marginals from a joint distribution over factor tuples.

    Avoids forking ``torch_tem`` for factored sensory spaces of size <= 45
    (e.g., 3x3x3 = 27) by decoding marginal factor posteriors from the joint
    softmax output.
    """
    if not factor_sizes or any(not _is_strict_int(s) or int(s) < 1 for s in factor_sizes):
        raise ValueError("factor_sizes must be a non-empty sequence of positive ints")
    sizes = tuple(int(s) for s in factor_sizes)
    probs = np.asarray(joint_probs, dtype=np.float64)
    if probs.ndim < 1:
        raise ValueError("joint_probs must have at least one dimension")
    if not np.all(np.isfinite(probs)) or np.any(probs < 0.0):
        raise ValueError("joint_probs must be finite and non-negative")

    vocab_dim = probs.shape[-1]
    if active_indices is not None:
        if not active_indices:
            raise ValueError("active_indices must be non-empty when provided")
        idx_list = [int(i) for i in active_indices]
        for raw, idx in zip(active_indices, idx_list):
            if not _is_strict_int(raw) or not 0 <= idx < vocab_dim:
                raise ValueError(f"active index {raw!r} outside [0, {vocab_dim})")
        if len(set(idx_list)) != len(idx_list):
            raise ValueError("active_indices must not contain duplicates")
        selected = probs[..., idx_list]
    else:
        selected = probs

    expected_joint = math.prod(sizes)
    if selected.shape[-1] != expected_joint:
        raise ValueError(
            f"selected joint dimension {selected.shape[-1]} != prod(factor_sizes) {expected_joint}"
        )

    mass = selected.sum(axis=-1, keepdims=True)
    if np.any(mass <= 0.0) or not np.all(np.isfinite(mass)):
        raise ValueError("probability mass over active factor states must be strictly positive")
    normalized = selected / mass

    base_ndim = probs.ndim - 1
    reshaped = normalized.reshape(*selected.shape[:-1], *sizes)
    marginals: list[np.ndarray] = []
    for axis_offset in range(len(sizes)):
        sum_axes = tuple(
            base_ndim + other for other in range(len(sizes)) if other != axis_offset
        )
        marginals.append(reshaped.sum(axis=sum_axes) if sum_axes else reshaped)
    return marginals


# ---------------------------------------------- train-only quantile binning


class TrainOnlyQuantileBinner:
    """Quantile discretizer that refuses fitting on non-train splits."""

    def __init__(self) -> None:
        self._fitted = False
        self._feature_name: str | None = None
        self._requested_bins: int | None = None
        self._effective_bins: int | None = None
        self._edges: np.ndarray | None = None
        self._interior_edges: np.ndarray | None = None
        self._sha256: str | None = None

    @property
    def is_fitted(self) -> bool:
        return self._fitted

    @property
    def sha256(self) -> str:
        if not self._fitted or self._sha256 is None:
            raise RuntimeError("binner has not been fitted")
        return self._sha256

    def fit(
        self,
        values: Sequence[float] | np.ndarray,
        *,
        split: str,
        n_bins: int,
        feature_name: str,
    ) -> "TrainOnlyQuantileBinner":
        if self._fitted:
            raise RuntimeError("TrainOnlyQuantileBinner cannot be refitted")
        if split != "train":
            raise ValueError(
                f"TrainOnlyQuantileBinner.fit refuses non-train split {split!r} to prevent leakage"
            )
        if not _is_strict_int(n_bins) or int(n_bins) < 2:
            raise ValueError(f"n_bins must be an integer >= 2, got {n_bins!r}")
        if not isinstance(feature_name, str) or not feature_name.strip():
            raise ValueError("feature_name must be a non-empty string")

        arr = np.asarray(values, dtype=np.float64)
        if arr.ndim != 1 or arr.size == 0:
            raise ValueError("values must be a non-empty 1D sequence")
        if not np.all(np.isfinite(arr)):
            raise ValueError("values must contain only finite numbers")

        quantiles = np.linspace(0.0, 1.0, int(n_bins) + 1)
        raw_edges = np.quantile(arr, quantiles)
        unique_edges = np.unique(raw_edges)
        interior = (
            unique_edges[1:-1].copy()
            if unique_edges.size >= 2
            else np.empty(0, dtype=np.float64)
        )
        interior.setflags(write=False)
        raw_edges.setflags(write=False)

        self._feature_name = feature_name.strip()
        self._requested_bins = int(n_bins)
        self._effective_bins = int(interior.size + 1)
        self._edges = raw_edges
        self._interior_edges = interior
        payload = {
            "feature_name": self._feature_name,
            "requested_bins": self._requested_bins,
            "effective_bins": self._effective_bins,
            "raw_edges": [float(x) for x in raw_edges.tolist()],
            "interior_edges": [float(x) for x in interior.tolist()],
        }
        self._sha256 = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
        self._fitted = True
        return self

    def transform(self, values: Sequence[float] | np.ndarray) -> np.ndarray:
        if not self._fitted or self._interior_edges is None:
            raise RuntimeError("TrainOnlyQuantileBinner must be fitted before transform")
        arr = np.asarray(values, dtype=np.float64)
        if arr.size == 0:
            raise ValueError("values must be non-empty")
        if not np.all(np.isfinite(arr)):
            raise ValueError("values must contain only finite numbers")
        return np.searchsorted(self._interior_edges, arr, side="right").astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        if not self._fitted or self._edges is None or self._interior_edges is None:
            raise RuntimeError("TrainOnlyQuantileBinner has not been fitted")
        return {
            "feature_name": self._feature_name,
            "fit_split": "train",
            "requested_bins": self._requested_bins,
            "effective_bins": self._effective_bins,
            "raw_edges": [float(x) for x in self._edges.tolist()],
            "interior_edges": [float(x) for x in self._interior_edges.tolist()],
            "sha256": self._sha256,
        }


# ------------------------------------------- perceptual aliasing diagnostics


def aliasing_diagnostics(
    building_cue_assignments: Sequence[Sequence[int]],
    *,
    vocab_size: int = 45,
) -> dict[str, Any]:
    """Compute separate corpus-level and within-building aliasing metrics."""
    if not _is_strict_int(vocab_size) or int(vocab_size) < 1:
        raise ValueError("vocab_size must be a positive integer")
    vocab = int(vocab_size)
    if not building_cue_assignments:
        raise ValueError("building_cue_assignments must be non-empty")

    corpus_counts: Counter[int] = Counter()
    per_building: list[dict[str, Any]] = []
    total_rooms = 0

    for b_idx, assignment in enumerate(building_cue_assignments):
        if not assignment:
            raise ValueError(f"building {b_idx} has an empty cue assignment")
        cues = []
        for cue in assignment:
            if not _is_strict_int(cue) or not 0 <= int(cue) < vocab:
                raise ValueError(f"cue {cue!r} in building {b_idx} outside [0, {vocab})")
            cues.append(int(cue))
        counts = Counter(cues)
        corpus_counts.update(counts)
        room_count = len(cues)
        total_rooms += room_count
        unique_cues = len(counts)
        entropy_b, perp_b = _entropy_and_perplexity(list(counts.values()))
        aliased_rooms = sum(cnt for cnt in counts.values() if cnt >= 2)
        per_building.append({
            "building_index": b_idx,
            "room_count": room_count,
            "unique_cues": unique_cues,
            "within_building_entropy_nats": entropy_b,
            "within_building_perplexity": perp_b,
            "perplexity_over_room_count": perp_b / room_count,
            "avg_multiplicity": room_count / unique_cues,
            "max_multiplicity": max(counts.values()),
            "aliased_room_fraction": aliased_rooms / room_count,
        })

    corpus_entropy, corpus_eff_vocab = _entropy_and_perplexity(list(corpus_counts.values()))
    n_buildings = len(per_building)
    return {
        "num_buildings": n_buildings,
        "total_rooms": total_rooms,
        "vocab_size": vocab,
        "corpus_support": len(corpus_counts),
        "corpus_entropy_nats": corpus_entropy,
        "corpus_effective_vocab": corpus_eff_vocab,
        "max_cue_frequency": max(corpus_counts.values()) / total_rooms,
        "mean_within_building_perplexity": math.fsum(
            b["within_building_perplexity"] for b in per_building
        ) / n_buildings,
        "mean_avg_multiplicity": math.fsum(
            b["avg_multiplicity"] for b in per_building
        ) / n_buildings,
        "max_building_multiplicity": max(b["max_multiplicity"] for b in per_building),
        "mean_aliased_room_fraction": math.fsum(
            b["aliased_room_fraction"] for b in per_building
        ) / n_buildings,
        "per_building": per_building,
    }


# ----------------------------- topological leakage & split-hygiene validators


def validate_local_sensory_schema(
    feature_names: Sequence[str],
    *,
    allowed_features: set[str] | frozenset[str] | None = None,
) -> dict[str, Any]:
    """Fail closed if any global Space Syntax or 1-hop lookahead feature appears."""
    if not feature_names:
        raise ValueError("feature_names must be non-empty")

    normalized_names: list[str] = []
    rejected: list[tuple[str, str]] = []
    unknown: list[str] = []

    allowed_norm = (
        {_normalize_feature_name(item) for item in allowed_features}
        if allowed_features is not None
        else None
    )

    for raw in feature_names:
        norm = _normalize_feature_name(raw)
        normalized_names.append(norm)
        if norm in BANNED_NONLOCAL_FEATURES or any(sub in norm for sub in _BANNED_SUBSTRINGS):
            rejected.append((raw, norm))
        elif allowed_norm is not None and norm not in allowed_norm:
            unknown.append(raw)

    if rejected:
        bad = ", ".join(f"{raw!r} ({norm})" for raw, norm in rejected)
        raise ValueError(f"banned non-local / Space Syntax features in sensory input: {bad}")
    if unknown:
        raise ValueError(f"features outside declared local allowlist: {unknown!r}")

    return {
        "valid": True,
        "feature_count": len(normalized_names),
        "normalized_features": normalized_names,
    }


def validate_cue_assignment(
    assignment: Sequence[int],
    *,
    n_nodes: int,
    vocab_size: int = 45,
    allow_repetition: bool = False,
    max_multiplicity: int | None = None,
) -> dict[str, Any]:
    """Validate a building cue assignment with strict uniqueness by default."""
    if not _is_strict_int(n_nodes) or int(n_nodes) < 1:
        raise ValueError("n_nodes must be a positive integer")
    if not _is_strict_int(vocab_size) or int(vocab_size) < 1:
        raise ValueError("vocab_size must be a positive integer")
    if max_multiplicity is not None and (
        not _is_strict_int(max_multiplicity) or int(max_multiplicity) < 1
    ):
        raise ValueError("max_multiplicity must be a positive integer when provided")

    expected_nodes = int(n_nodes)
    vocab = int(vocab_size)
    if len(assignment) != expected_nodes:
        raise ValueError(f"expected {expected_nodes} room cues, got {len(assignment)}")

    cues = []
    for idx, cue in enumerate(assignment):
        if not _is_strict_int(cue) or not 0 <= int(cue) < vocab:
            raise ValueError(f"cue {cue!r} at room {idx} outside [0, {vocab})")
        cues.append(int(cue))

    counts = Counter(cues)
    observed_max_mult = max(counts.values())
    if not allow_repetition and observed_max_mult > 1:
        raise ValueError("repeated cues forbidden when allow_repetition=False")
    if max_multiplicity is not None and observed_max_mult > int(max_multiplicity):
        raise ValueError(
            f"cue multiplicity {observed_max_mult} exceeds max_multiplicity={max_multiplicity}"
        )

    return {
        "valid": True,
        "n_nodes": expected_nodes,
        "unique_cues": len(counts),
        "allow_repetition": bool(allow_repetition),
        "avg_multiplicity": expected_nodes / len(counts),
        "max_multiplicity": observed_max_mult,
    }


def validate_whole_building_splits(
    records: Sequence[dict[str, Any]],
    *,
    building_key: str = "building_id",
    split_key: str = "split",
    template_key: str | None = None,
) -> dict[str, Any]:
    """Enforce zero building_id (and optional template_key) leakage across splits."""
    if not records:
        raise ValueError("records must be non-empty")

    buildings_by_split: dict[str, set[str]] = {split: set() for split in VALID_SPLITS}
    templates_by_split: dict[str, set[str]] = {split: set() for split in VALID_SPLITS}

    for idx, record in enumerate(records):
        if not isinstance(record, dict):
            raise ValueError(f"record {idx} must be a dict")
        split = record.get(split_key)
        if split not in VALID_SPLITS:
            raise ValueError(f"record {idx} has invalid split {split!r}")
        building_id = record.get(building_key)
        if not isinstance(building_id, str) or not building_id.strip():
            raise ValueError(f"record {idx} missing non-empty {building_key!r}")
        buildings_by_split[split].add(building_id)

        if template_key is not None:
            template_id = record.get(template_key)
            if not isinstance(template_id, str) or not template_id.strip():
                raise ValueError(f"record {idx} missing non-empty {template_key!r}")
            templates_by_split[split].add(template_id)

    for i, left in enumerate(VALID_SPLITS):
        for right in VALID_SPLITS[i + 1 :]:
            building_overlap = sorted(buildings_by_split[left] & buildings_by_split[right])
            if building_overlap:
                raise ValueError(
                    f"whole-building split leak between {left} and {right}: {building_overlap}"
                )
            if template_key is not None:
                template_overlap = sorted(templates_by_split[left] & templates_by_split[right])
                if template_overlap:
                    raise ValueError(
                        f"plan-template split leak between {left} and {right}: {template_overlap}"
                    )

    return {
        "valid": True,
        "records": len(records),
        "building_counts": {split: len(vals) for split, vals in buildings_by_split.items()},
        "template_counts": (
            {split: len(vals) for split, vals in templates_by_split.items()}
            if template_key is not None
            else None
        ),
    }
