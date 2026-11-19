"""Public readouts: no fitted supports, probabilities or secret-state log."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch

from .baselines import MarkingConfig, keyed_uniforms, load_dmark, load_wmdlm
from .dmark import native_readout
from .io import canonical_method, validate_record
from .scores import (
    dilated_edges,
    dilated_state,
    pair_reward,
    parent_map,
    side_state,
    token_reward,
)
from .transport import TransportConfig


def public_blocks(record: dict[str, Any]) -> list[dict[str, int]]:
    """Validate original fitted geometry, never rebuild it on observed text."""
    blocks = record.get("public_blocks")
    if not isinstance(blocks, list) or not blocks:
        raise ValueError("missing original public block geometry")
    requested = record["recipe"]["max_new_tokens"]
    if type(requested) is not int or requested <= 0:
        raise ValueError("invalid original generation budget")
    previous_hi = 0
    previous_index = -1
    for block in blocks:
        if not isinstance(block, dict) or any(
            type(block.get(name)) is not int
            for name in ("block_index", "lo", "hi")
        ):
            raise ValueError("invalid public block bounds")
        index, lo, hi = (block[name] for name in ("block_index", "lo", "hi"))
        if (
            index <= previous_index
            or lo != previous_hi
            or not lo < hi
            or hi > requested
            or hi - lo > record["recipe"]["block_length"]
        ):
            raise ValueError("invalid or noncontiguous public blocks")
        previous_index, previous_hi = index, hi
    if previous_hi != requested:
        raise ValueError("public blocks must cover the original budget")
    return blocks


def score_record(
    record: dict[str, Any],
    *,
    key: int,
    method: str | None = None,
    tokenizer: Any = None,
    dmark_bitmap: str | None = None,
    upstream: Any = None,
) -> dict[str, Any]:
    """Read observed rewards; calibration is a separate empirical operation."""
    validate_record(record)
    recipe = record["recipe"]
    method = canonical_method(method or recipe["method"])
    tokens = record["token_ids"]
    if not tokens:
        raise ValueError("empty generated text has no detection statistic")
    block_length = recipe["block_length"]
    states = recipe["states"]
    level = recipe["level"]
    topology = recipe["topology"]
    if type(block_length) is not int or block_length <= 0:
        raise ValueError("block_length must be a positive integer")
    if type(states) is not int or states < 2:
        raise ValueError("states must be an integer >= 2")
    if level not in {"token", "block", "commit"}:
        raise ValueError("unknown generation level")
    blocks = public_blocks(record)
    if len(tokens) > recipe["max_new_tokens"]:
        raise ValueError("observed tokens exceed the original budget")
    values: list[float] = []
    if method == "tidemark" and topology == "dilated":
        if recipe.get("public_position_origin") != "generated_token_0":
            raise ValueError("dilation requires generated_token_0 origin")
        prompt = record["prompt_token_ids"]
        edges = dilated_edges(
            recipe["max_new_tokens"],
            len(prompt),
            [(b["block_index"], b["lo"], b["hi"]) for b in blocks],
            recipe.get("dilation_stride", 5),
        )
        values = [
            pair_reward(
                tokens[edge.right],
                prompt[len(prompt) + edge.left]
                if edge.left < 0
                else tokens[edge.left],
                dilated_state(edge.block, edge.residue, key, states),
                states,
            )
            for edge in edges
            if edge.right < len(tokens)
        ]
    elif method == "tidemark":
        if level == "token":
            raise ValueError("singleton pair-only TIDEmark has no signal")
        requested = recipe["max_new_tokens"]
        if type(requested) is not int or requested < len(tokens):
            raise ValueError("invalid original generation geometry")
        for block in blocks:
            start = block["lo"]
            count = block["hi"] - start
            _, parents = parent_map(count, topology)
            observed = max(0, min(count, len(tokens) - start))
            if level == "commit":
                if topology != "chain":
                    raise ValueError("commit-time public detector uses Chain")
                edges = (
                    (left, right)
                    for left in range(observed)
                    for right in range(left + 1, observed)
                )
            else:
                edges = (
                    (child, parent)
                    for child, parent in parents.items()
                    if child < observed and parent < observed
                )
            state = side_state(block["block_index"], key, states)
            values.extend(
                pair_reward(
                    tokens[start + child],
                    tokens[start + parent],
                    state,
                    states,
                )
                for child, parent in edges
            )
    elif method == "hw":
        addresses = {
            position: block["block_index"]
            for block in blocks
            for position in range(block["lo"], block["hi"])
        }
        for position, token in enumerate(tokens):
            address = position if level == "token" else addresses[position]
            state = side_state(address, key, states)
            values.append(token_reward(token, state, states))
    elif method in {"kgw", "gumbel"}:
        gamma = recipe["gamma"]
        for position, token in enumerate(tokens):
            uniform = float(keyed_uniforms(position, key, [token])[0])
            if method == "kgw":
                values.append(
                    (float(uniform < gamma) - gamma)
                    / math.sqrt(gamma * (1 - gamma))
                )
            else:
                values.append(-math.log1p(-uniform) - 1.0)
    elif method == "dmark":
        if tokenizer is None:
            raise ValueError("DMark requires its tokenizer and bitmap")
        if any(
            token >= len(tokenizer)
            for token in (*record["prompt_token_ids"], *tokens)
        ):
            raise ValueError(
                "DMark token outside eligible tokenizer vocabulary"
            )
        config = MarkingConfig(
            method="dmark",
            level="token",
            topology="chain",
            key=key,
            transport=TransportConfig(),
            gamma=recipe["gamma"],
            delta=recipe["delta"],
            dmark_bitmap=dmark_bitmap,
            dmark_strategy=recipe["dmark_strategy"],
        )
        if upstream is None:
            upstream = load_dmark(config, len(tokenizer))
        bitmap = upstream.bitmap
        bitmap.validate_config(
            key=key, gamma=config.gamma, vocab_size=len(tokenizer)
        )
        if "dmark_artifact" in recipe:
            binding = recipe["dmark_artifact"]
            if not isinstance(binding, dict):
                raise ValueError("DMark artifact binding must be an object")
            expected = {
                "vocab_size": bitmap.vocab_size,
                "eligible_vocab_size": len(tokenizer),
                "row_sha256": bitmap.meta_row.checksum_sha256,
                "column_sha256": bitmap.meta_col.checksum_sha256,
                "upstream_revision": bitmap.meta_row.upstream_revision,
                "index_policy": "identity_prefix_no_remapping",
            }
            for name, value in expected.items():
                actual = binding.get(name)
                if type(actual) is not type(value) or actual != value:
                    raise ValueError(
                        f"DMark artifact binding mismatch: {name}"
                    )
        result = native_readout(
            tokens,
            record["prompt_token_ids"],
            bitmap,
            config.gamma,
        )
        result["artifact_binding"] = (
            "matched_record_receipt"
            if "dmark_artifact" in recipe
            else "legacy_unbound"
        )
        return result
    elif method == "wmdlm":
        if tokenizer is None or key != 42:
            raise ValueError(
                "WM-DLM requires its tokenizer and upstream key42"
            )
        if len(tokens) < 2:
            raise ValueError("WM-DLM needs at least two observed tokens")
        if upstream is None:
            upstream = load_wmdlm(
                tokenizer,
                "cpu",
                recipe["context_temperature"],
            )
        result = upstream.detect(torch.tensor(tokens, dtype=torch.long))
        p_value = result.get("p_value")
        if p_value is None or not math.isfinite(p_value) or p_value <= 0:
            raise RuntimeError("upstream WM-DLM returned an invalid p-value")
        return {
            "method": method,
            "score": -math.log(p_value),
            "terms": len(tokens) - 1,
            "score_units": "negative_log_native_p",
            "calibration": "upstream_binomial_not_empirically_validated",
            "native_p_value": p_value,
        }
    else:
        raise ValueError(
            f"{method!r} is not a detection method; score clean text with "
            "--method set to the matched watermark"
        )
    if not values:
        raise ValueError("no observable watermark terms in this text")
    return {
        "method": method,
        "score": math.fsum(values) / math.sqrt(len(values)),
        "terms": len(values),
        "score_units": "sum_reward_divided_by_sqrt_terms",
        "calibration": "empirical_clean_calibration_required",
        "native_p_value": None,
    }


def key_randomization_test(
    record: dict[str, Any],
    *,
    key: int,
    method: str | None = None,
    trials: int = 255,
    seed: int = 42,
) -> dict[str, Any]:
    """A finite Monte Carlo key-null test, not a Gaussian/FPR certificate."""
    if trials <= 0:
        raise ValueError("key-null trials must be positive")
    method = canonical_method(method or record["recipe"]["method"])
    if method not in {"tidemark", "hw", "kgw", "gumbel"}:
        raise ValueError("key randomization is unavailable for this upstream")
    observed = score_record(record, key=key, method=method)["score"]
    rng = np.random.default_rng(seed)
    exceedances = sum(
        score_record(record, key=int(null_key), method=method)["score"]
        >= observed
        for null_key in rng.integers(0, 2**31, size=trials)
    )
    return {
        "key_null_p_value": (exceedances + 1) / (trials + 1),
        "key_null_trials": trials,
        "key_null_seed": seed,
        "key_null": "uniform_31bit_key_fixed_observed_text",
    }
