"""Anti-shortcut baselines and causal probes for TEM evaluation.

This module implements evaluation-only controls for architectural-cue and
spatial-recall experiments without altering existing training scripts or
upstream ``torch_tem``:

1. ``EmpiricalMarginalBaseline``: train-split empirical marginal distribution
   and matched-entropy random sampler (replaces naive 1/K uniform baselines
   when cue frequencies are skewed).
2. ``permute_building_cues`` / ``apply_persistent_cue_permutation``: persistent
   within-building room-to-cue permutation that keeps episodic room identity
   consistent across revisits while breaking cue-to-topology regularities.
3. ``ablate_actions_transcript``: zero-odometry (stay) and shuffled-action
   probes for transcript dicts and raw action sequences.
4. ``FirstOrderMarkovBaseline``: action-conditioned P(x_t | x_{t-1}, a_{t-1}),
   action-blind P(x_t | x_{t-1}), and strictly causal episode-local transition
   predictors.
5. ``score_predictions``: calibrated top-1, NLL, entropy, and Brier scoring.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import copy
import hashlib
import json
import math
import random
from typing import Any, Sequence

import numpy as np


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, bool)


def _canonical_digest(value: Any) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _seed_to_uint64(seed: int | str) -> int:
    digest = hashlib.sha256(f"tem-control:{seed}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little")


# ------------------------------------------- matched-entropy marginal baseline


class EmpiricalMarginalBaseline:
    """Empirical cue marginal P_train(x) with matched-entropy sampling."""

    def __init__(self) -> None:
        self._fitted = False
        self._vocab_size: int | None = None
        self._smoothing: float | None = None
        self._probs: np.ndarray | None = None
        self._entropy_nats: float | None = None

    @property
    def probs(self) -> np.ndarray:
        if not self._fitted or self._probs is None:
            raise RuntimeError("EmpiricalMarginalBaseline must be fitted first")
        return self._probs.copy()

    @property
    def entropy_nats(self) -> float:
        if not self._fitted or self._entropy_nats is None:
            raise RuntimeError("EmpiricalMarginalBaseline must be fitted first")
        return self._entropy_nats

    @property
    def perplexity(self) -> float:
        return math.exp(self.entropy_nats)

    def fit(
        self,
        train_cue_sequences: Sequence[Sequence[int]],
        *,
        vocab_size: int = 45,
        smoothing: float = 0.0,
        split: str = "train",
    ) -> "EmpiricalMarginalBaseline":
        if split != "train":
            raise ValueError(
                f"EmpiricalMarginalBaseline.fit refuses non-train split {split!r}"
            )
        if not _is_strict_int(vocab_size) or int(vocab_size) < 1:
            raise ValueError("vocab_size must be a positive integer")
        if isinstance(smoothing, bool) or not math.isfinite(float(smoothing)) or float(smoothing) < 0.0:
            raise ValueError("smoothing must be finite and non-negative")
        if not train_cue_sequences:
            raise ValueError("train_cue_sequences must be non-empty")

        vocab = int(vocab_size)
        alpha = float(smoothing)
        counts = np.full(vocab, alpha, dtype=np.float64)
        observed = 0
        for seq_idx, seq in enumerate(train_cue_sequences):
            if not seq:
                raise ValueError(f"cue sequence {seq_idx} is empty")
            for cue in seq:
                if not _is_strict_int(cue) or not 0 <= int(cue) < vocab:
                    raise ValueError(f"cue {cue!r} in sequence {seq_idx} outside [0, {vocab})")
                counts[int(cue)] += 1.0
                observed += 1
        if observed == 0 or counts.sum() <= 0.0:
            raise ValueError("training sequences contain no positive probability mass")

        probs = counts / counts.sum()
        nz = probs[probs > 0.0]
        entropy = float(-np.sum(nz * np.log(nz)))
        if abs(entropy) < 1e-15:
            entropy = 0.0

        self._vocab_size = vocab
        self._smoothing = alpha
        self._probs = probs
        self._entropy_nats = entropy
        self._fitted = True
        return self

    def predict_proba(self, n: int = 1) -> np.ndarray:
        if not self._fitted or self._probs is None:
            raise RuntimeError("EmpiricalMarginalBaseline must be fitted before predict_proba")
        if not _is_strict_int(n) or int(n) < 1:
            raise ValueError("n must be a positive integer")
        return np.tile(self._probs, (int(n), 1))

    def sample_matched_entropy(self, n: int, *, seed: int | str) -> np.ndarray:
        if not self._fitted or self._probs is None or self._vocab_size is None:
            raise RuntimeError("EmpiricalMarginalBaseline must be fitted before sampling")
        if not _is_strict_int(n) or int(n) < 1:
            raise ValueError("n must be a positive integer")
        rng = np.random.Generator(np.random.PCG64(_seed_to_uint64(seed)))
        return rng.choice(self._vocab_size, size=int(n), replace=True, p=self._probs).astype(
            np.int64
        )


# ------------------------------------ persistent within-building cue permutation


def permute_building_cues(
    room_to_cue: Sequence[int],
    *,
    seed: int | str,
    require_derangement: bool = True,
) -> tuple[int, ...]:
    """Permute cues persistently across rooms within one building.

    Preserves the cue multiset and guarantees every room keeps one consistent
    cue across revisits, separating episodic recall from cue-to-topology priors.
    """
    if not room_to_cue:
        raise ValueError("room_to_cue must be non-empty")
    original = tuple(int(c) for c in room_to_cue)
    for raw in room_to_cue:
        if not _is_strict_int(raw):
            raise ValueError(f"room_to_cue entries must be integers, got {raw!r}")

    if len(set(original)) <= 1:
        return original

    n = len(original)
    rng = random.Random(f"persistent-cue-perm:{seed}:{original}")
    best_candidate: tuple[int, ...] | None = None
    best_fixed_points = n + 1

    for _ in range(256):
        indices = list(range(n))
        rng.shuffle(indices)
        candidate = tuple(original[idx] for idx in indices)
        if candidate == original and require_derangement:
            continue
        fixed = sum(1 for a, b in zip(original, candidate) if a == b)
        if fixed == 0:
            return candidate
        if fixed < best_fixed_points:
            best_fixed_points = fixed
            best_candidate = candidate

    if best_candidate is not None:
        return best_candidate

    # Guaranteed non-identical cyclic fallback whenever >1 distinct cues exist.
    for shift in range(1, n):
        candidate = original[shift:] + original[:shift]
        if candidate != original:
            return candidate
    return original


def apply_persistent_cue_permutation(
    node_sequence: Sequence[int],
    permuted_room_to_cue: Sequence[int],
) -> tuple[int, ...]:
    """Replay a node trajectory under a permuted room-to-cue mapping."""
    if not node_sequence:
        raise ValueError("node_sequence must be non-empty")
    if not permuted_room_to_cue:
        raise ValueError("permuted_room_to_cue must be non-empty")
    n_rooms = len(permuted_room_to_cue)
    replayed = []
    for step_idx, node in enumerate(node_sequence):
        if not _is_strict_int(node) or not 0 <= int(node) < n_rooms:
            raise ValueError(f"node {node!r} at step {step_idx} outside [0, {n_rooms})")
        replayed.append(int(permuted_room_to_cue[int(node)]))
    return tuple(replayed)


# ----------------------------------------- action-ablated / zero-odometry probe


def _shuffle_actions(
    actions: Sequence[int], *, seed: int | str | None, context: Any
) -> list[int]:
    orig = [int(a) for a in actions]
    if len(set(orig)) <= 1:
        return orig
    seed_key = seed if seed is not None else _canonical_digest(context)
    rng = random.Random(f"ablate-actions:{seed_key}")
    for _ in range(128):
        shuffled = list(orig)
        rng.shuffle(shuffled)
        if shuffled != orig:
            return shuffled
    for shift in range(1, len(orig)):
        rotated = orig[shift:] + orig[:shift]
        if rotated != orig:
            return rotated
    return orig


def ablate_actions_transcript(
    payload: dict[str, Any] | Sequence[int],
    *,
    mode: str = "zero",
    seed: int | str | None = None,
    stay_action: int = 0,
) -> dict[str, Any] | list[int] | tuple[int, ...]:
    """Ablate outbound actions without mutating sensory cues or caller inputs.

    Supports both public transcript dicts
    (``{"transcript": [{"cue": ..., "outbound_action": ...}, ...]}``) and raw
    action sequences.
    """
    if mode not in ("zero", "shuffled"):
        raise ValueError(f"mode must be 'zero' or 'shuffled', got {mode!r}")
    if not _is_strict_int(stay_action):
        raise ValueError("stay_action must be an integer")
    stay = int(stay_action)

    if isinstance(payload, dict):
        if "transcript" not in payload or not isinstance(payload["transcript"], list):
            raise ValueError("transcript dict must contain a 'transcript' list")
        events = payload["transcript"]
        if not events:
            raise ValueError("transcript list must be non-empty")
        actions: list[int] = []
        for idx, event in enumerate(events):
            if not isinstance(event, dict) or "cue" not in event or "outbound_action" not in event:
                raise ValueError(f"transcript event {idx} missing 'cue' or 'outbound_action'")
            act = event["outbound_action"]
            if not _is_strict_int(act):
                raise ValueError(f"outbound_action at {idx} must be an int, got {act!r}")
            actions.append(int(act))

        new_actions = (
            [stay] * len(actions)
            if mode == "zero"
            else _shuffle_actions(actions, seed=seed, context=payload)
        )
        out = copy.deepcopy(payload)
        for event, new_act in zip(out["transcript"], new_actions):
            event["outbound_action"] = new_act
        return out

    if isinstance(payload, (list, tuple)):
        if not payload:
            raise ValueError("action sequence must be non-empty")
        actions = []
        for idx, act in enumerate(payload):
            if not _is_strict_int(act):
                raise ValueError(f"action at {idx} must be an int, got {act!r}")
            actions.append(int(act))
        new_actions = (
            [stay] * len(actions)
            if mode == "zero"
            else _shuffle_actions(actions, seed=seed, context=actions)
        )
        return tuple(new_actions) if isinstance(payload, tuple) else new_actions

    raise TypeError(f"expected transcript dict or action sequence, got {type(payload)!r}")


# ------------------------------------------------ 1st-order Markov baselines


class FirstOrderMarkovBaseline:
    """1st-order Markov transition baseline with clean backoff.

    Supports both corpus-fitted transition tables (train-split only) and
    strictly causal prefix-only within-episode estimation.
    """

    def __init__(self) -> None:
        self._fitted = False
        self._vocab_size: int | None = None
        self._smoothing: float | None = None
        self._action_pair_counts: dict[tuple[int, int], np.ndarray] = {}
        self._cue_pair_counts: dict[int, np.ndarray] = {}
        self._marginal_counts: np.ndarray | None = None

    def fit(
        self,
        train_episodes: Sequence[tuple[Sequence[int], Sequence[int]]],
        *,
        vocab_size: int = 45,
        smoothing: float = 1e-3,
        split: str = "train",
    ) -> "FirstOrderMarkovBaseline":
        if split != "train":
            raise ValueError(
                f"FirstOrderMarkovBaseline.fit refuses non-train split {split!r}"
            )
        if not _is_strict_int(vocab_size) or int(vocab_size) < 1:
            raise ValueError("vocab_size must be a positive integer")
        if isinstance(smoothing, bool) or not math.isfinite(float(smoothing)) or float(smoothing) <= 0.0:
            raise ValueError("smoothing must be finite and > 0")
        if not train_episodes:
            raise ValueError("train_episodes must be non-empty")

        vocab = int(vocab_size)
        alpha = float(smoothing)
        action_counts: dict[tuple[int, int], np.ndarray] = defaultdict(
            lambda: np.zeros(vocab, dtype=np.float64)
        )
        cue_counts: dict[int, np.ndarray] = defaultdict(
            lambda: np.zeros(vocab, dtype=np.float64)
        )
        marginal = np.zeros(vocab, dtype=np.float64)

        transitions_seen = 0
        for ep_idx, episode in enumerate(train_episodes):
            if not isinstance(episode, (tuple, list)) or len(episode) != 2:
                raise ValueError(f"episode {ep_idx} must be a (cues, actions) pair")
            cues, actions = episode
            if not cues or len(cues) != len(actions):
                raise ValueError(f"episode {ep_idx} must have equal non-empty cues and actions")
            for step_idx, (cue, act) in enumerate(zip(cues, actions)):
                if not _is_strict_int(cue) or not 0 <= int(cue) < vocab:
                    raise ValueError(f"cue {cue!r} at episode {ep_idx} step {step_idx} invalid")
                if not _is_strict_int(act):
                    raise ValueError(f"action {act!r} at episode {ep_idx} step {step_idx} invalid")
                marginal[int(cue)] += 1.0

            for t in range(1, len(cues)):
                prev_c = int(cues[t - 1])
                prev_a = int(actions[t - 1])
                nxt_c = int(cues[t])
                action_counts[(prev_c, prev_a)][nxt_c] += 1.0
                cue_counts[prev_c][nxt_c] += 1.0
                transitions_seen += 1

        if transitions_seen == 0:
            raise ValueError("train_episodes must contain at least one length >= 2 episode")

        self._vocab_size = vocab
        self._smoothing = alpha
        self._action_pair_counts = dict(action_counts)
        self._cue_pair_counts = dict(cue_counts)
        self._marginal_counts = marginal
        self._fitted = True
        return self

    def _normalize(self, counts: np.ndarray) -> np.ndarray:
        assert self._vocab_size is not None and self._smoothing is not None
        smoothed = counts + self._smoothing
        return smoothed / smoothed.sum()

    def predict_proba(
        self,
        prev_cue: int,
        prev_action: int | None = None,
        *,
        use_action: bool = True,
    ) -> np.ndarray:
        if not self._fitted or self._vocab_size is None or self._marginal_counts is None:
            raise RuntimeError("FirstOrderMarkovBaseline must be fitted before predict_proba")
        if not _is_strict_int(prev_cue) or not 0 <= int(prev_cue) < self._vocab_size:
            raise ValueError(f"prev_cue {prev_cue!r} outside [0, {self._vocab_size})")
        c = int(prev_cue)
        if use_action and prev_action is not None:
            if not _is_strict_int(prev_action):
                raise ValueError(f"prev_action {prev_action!r} must be an int")
            key = (c, int(prev_action))
            if key in self._action_pair_counts:
                return self._normalize(self._action_pair_counts[key])
        if c in self._cue_pair_counts:
            return self._normalize(self._cue_pair_counts[c])
        return self._normalize(self._marginal_counts)

    @staticmethod
    def predict_episode_local(
        cues: Sequence[int],
        actions: Sequence[int],
        *,
        vocab_size: int = 45,
        smoothing: float = 1e-3,
        use_action: bool = True,
    ) -> np.ndarray:
        """Strictly causal prefix-only 1st-order transition predictor.

        Predicts ``cues[t]`` using only ``0..t-1`` transitions observed before
        step ``t`` (never peeking at ``cues[t]`` or future steps).
        """
        if not _is_strict_int(vocab_size) or int(vocab_size) < 1:
            raise ValueError("vocab_size must be a positive integer")
        if isinstance(smoothing, bool) or not math.isfinite(float(smoothing)) or float(smoothing) <= 0.0:
            raise ValueError("smoothing must be finite and > 0")
        if not cues or len(cues) != len(actions):
            raise ValueError("cues and actions must be equal-length and non-empty")

        vocab = int(vocab_size)
        alpha = float(smoothing)
        for idx, (cue, act) in enumerate(zip(cues, actions)):
            if not _is_strict_int(cue) or not 0 <= int(cue) < vocab:
                raise ValueError(f"cue {cue!r} at step {idx} outside [0, {vocab})")
            if not _is_strict_int(act):
                raise ValueError(f"action {act!r} at step {idx} must be an int")

        n_steps = len(cues)
        out = np.zeros((n_steps, vocab), dtype=np.float64)
        out[0, :] = 1.0 / vocab

        action_counts: dict[tuple[int, int], np.ndarray] = {}
        cue_counts: dict[int, np.ndarray] = {}
        seen_counts = np.zeros(vocab, dtype=np.float64)
        seen_counts[int(cues[0])] += 1.0

        for t in range(1, n_steps):
            prev_c = int(cues[t - 1])
            prev_a = int(actions[t - 1])
            # Predict step t strictly from transitions completed before step t.
            if use_action and (prev_c, prev_a) in action_counts:
                counts = action_counts[(prev_c, prev_a)]
            elif prev_c in cue_counts:
                counts = cue_counts[prev_c]
            else:
                counts = seen_counts

            smoothed = counts + alpha
            out[t, :] = smoothed / smoothed.sum()

            # Update causal history only after emitting prediction for step t.
            cur_c = int(cues[t])
            seen_counts[cur_c] += 1.0
            if (prev_c, prev_a) not in action_counts:
                action_counts[(prev_c, prev_a)] = np.zeros(vocab, dtype=np.float64)
            action_counts[(prev_c, prev_a)][cur_c] += 1.0
            if prev_c not in cue_counts:
                cue_counts[prev_c] = np.zeros(vocab, dtype=np.float64)
            cue_counts[prev_c][cur_c] += 1.0

        return out


# ----------------------------------------------------------- prediction scorer


def score_predictions(
    probs: Sequence[Sequence[float]] | np.ndarray,
    targets: Sequence[int],
) -> dict[str, Any]:
    """Score predicted categorical distributions against target cue IDs."""
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr[None, :]
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] == 0:
        raise ValueError("probs must be a non-empty 2D array (or 1D for a single target)")
    if len(targets) != arr.shape[0]:
        raise ValueError(f"target count {len(targets)} != prediction count {arr.shape[0]}")
    if not np.all(np.isfinite(arr)) or np.any(arr < 0.0):
        raise ValueError("probs must contain finite non-negative numbers")

    row_sums = arr.sum(axis=1, keepdims=True)
    if np.any(row_sums <= 0.0):
        raise ValueError("every probability row must have positive sum")
    normed = arr / row_sums

    n_rows, vocab = normed.shape
    target_ids = []
    for idx, target in enumerate(targets):
        if not _is_strict_int(target) or not 0 <= int(target) < vocab:
            raise ValueError(f"target {target!r} at index {idx} outside [0, {vocab})")
        target_ids.append(int(target))

    preds = normed.argmax(axis=1)
    hits = [int(pred) == target for pred, target in zip(preds.tolist(), target_ids)]
    target_probs = np.clip(normed[np.arange(n_rows), target_ids], 1e-12, 1.0)
    nlls = -np.log(target_probs)
    entropies = -np.sum(normed * np.log(np.clip(normed, 1e-12, 1.0)), axis=1)

    one_hot = np.zeros_like(normed)
    one_hot[np.arange(n_rows), target_ids] = 1.0
    briers = np.sum((normed - one_hot) ** 2, axis=1)

    return {
        "count": n_rows,
        "top1": sum(hits) / n_rows,
        "mean_nll": float(np.mean(nlls)),
        "mean_entropy_nats": float(np.mean(entropies)),
        "mean_brier": float(np.mean(briers)),
    }
