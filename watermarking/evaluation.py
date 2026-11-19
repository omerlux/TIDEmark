"""Detection metrics with held-out calibration and bootstrap intervals."""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .io import canonical_method


def _scores(records: list[dict[str, Any]]) -> np.ndarray:
    if not records:
        raise ValueError("each evaluation population must be nonempty")
    values = np.asarray([record["detection"]["score"] for record in records])
    if values.ndim != 1 or not np.isfinite(values).all():
        raise ValueError("all detection scores must be finite scalars")
    return values.astype(np.float64)


def auc(positive: np.ndarray, negative: np.ndarray) -> float:
    """Tie-corrected Mann-Whitney AUC, without a quadratic pair matrix."""
    ordered = np.sort(negative)
    left = np.searchsorted(ordered, positive, side="left")
    right = np.searchsorted(ordered, positive, side="right")
    return float(np.mean((left + right) / (2 * len(negative))))


def threshold(scores: np.ndarray, fpr: float) -> float:
    """Strict 'score > threshold' gives calibration FPR at most the target."""
    if not 0 < fpr < 1:
        raise ValueError("FPR must be in (0, 1)")
    ordered = np.sort(scores)
    rank = math.ceil((1 - fpr) * len(ordered)) - 1
    return float(ordered[max(0, rank)])


def evaluate(
    positive: list[dict[str, Any]],
    clean: list[dict[str, Any]],
    calibration: list[dict[str, Any]],
    *,
    seed: int = 42,
    bootstrap: int = 1000,
) -> dict[str, Any]:
    if bootstrap < 1:
        raise ValueError("bootstrap repetitions must be positive")
    for population in (positive, clean, calibration):
        ids = [record["id"] for record in population]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate IDs within an evaluation population")
    if {record["id"] for record in [*positive, *clean]} & {
        record["id"] for record in calibration
    }:
        raise ValueError("clean test and calibration IDs must be disjoint")
    identities = {
        (
            canonical_method(record["detection"]["method"]),
            record["detection"]["score_units"],
        )
        for population in (positive, clean, calibration)
        for record in population
    }
    if len(identities) != 1:
        raise ValueError("cannot mix detection methods or score units")
    geometry = {
        (
            tuple(
                record["recipe"].get(field)
                for field in (
                    "model_id",
                    "revision",
                    "family",
                    "level",
                    "topology",
                    "block_length",
                    "max_new_tokens",
                    "states",
                    "input_temperature",
                    "proposal_temperature",
                    "output_temperature",
                    "top_p",
                    "cap",
                    "prompt_format",
                    "gamma",
                    "eligible_token_policy",
                    "draw_seed_policy",
                    "dilation_stride",
                    "public_position_origin",
                    "dilation_state_law",
                    "sampler",
                    "gamma_eb",
                    "early_stop",
                )
            )
            + (
                record["recipe"].get("steps")
                if record["recipe"].get("family") == "llada1"
                and record["recipe"].get("sampler", "low_confidence")
                == "low_confidence"
                else None,
            )
            + tuple(
                record["recipe"].get(field)
                if record["recipe"].get("family") == "llada21"
                else None
                for field in (
                    "threshold",
                    "editing_threshold",
                    "max_post_steps",
                )
            )
        )
        for population in (positive, clean, calibration)
        for record in population
    }
    if len(geometry) != 1:
        raise ValueError("evaluation requires matching model/input recipes")
    paired = {record["id"] for record in positive} == {
        record["id"] for record in clean
    }
    if paired:
        clean_by_id = {record["id"]: record for record in clean}
        clean = [clean_by_id[record["id"]] for record in positive]
    pos, neg, cal = (_scores(rows) for rows in (positive, clean, calibration))
    fprs = (0.01, 0.05, 0.1)
    cutoffs = [threshold(cal, rate) for rate in fprs]
    estimates = [auc(pos, neg)] + [
        float(np.mean(pos > cutoff)) for cutoff in cutoffs
    ]
    rng = np.random.default_rng(seed)
    samples = []
    for _ in range(bootstrap):
        indices = rng.integers(0, len(pos), size=len(pos))
        sampled_pos = pos[indices]
        sampled_neg = (
            neg[indices] if paired else rng.choice(neg, len(neg), replace=True)
        )
        sampled_cal = rng.choice(cal, len(cal), replace=True)
        samples.append(
            [auc(sampled_pos, sampled_neg)]
            + [
                float(np.mean(sampled_pos > threshold(sampled_cal, rate)))
                for rate in fprs
            ]
        )
    intervals = np.quantile(np.asarray(samples), [0.025, 0.975], axis=0)
    generation_seeds: set[int] = set()
    for population in (positive, clean, calibration):
        for record in population:
            generation_seed = record.get("seed")
            if generation_seed is not None:
                if not isinstance(generation_seed, int):
                    raise ValueError("generation seeds must be integers")
                generation_seeds.add(generation_seed)
    names = ["auc", "tpr_at_1pct_fpr", "tpr_at_5pct_fpr", "tpr_at_10pct_fpr"]
    return {
        "counts": {
            "positive": len(pos),
            "clean_test": len(neg),
            "clean_calibration": len(cal),
        },
        "metrics": {
            name: {"value": value, "ci95": intervals[:, index].tolist()}
            for index, (name, value) in enumerate(
                zip(names, estimates, strict=True)
            )
        },
        "observed_clean_test_fpr": {
            str(rate): float(np.mean(neg > cutoff))
            for rate, cutoff in zip(fprs, cutoffs, strict=True)
        },
        "thresholds": dict(zip(map(str, fprs), cutoffs, strict=True)),
        "decision": "score > threshold",
        "bootstrap_seed": seed,
        "bootstrap_repetitions": bootstrap,
        "uncertainty": (
            "paired prompt bootstrap, calibration refitted"
            if paired
            else "independent row bootstrap, calibration refitted"
        ),
        "generation_seeds": sorted(generation_seeds),
        "generation_seed_note": "missing seeds are not inferred",
        "task_quality": "not computed; use the dataset's task evaluator",
    }
