"""Addressable secrets and rewards shared by transport and public scoring."""

from __future__ import annotations

import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from numbers import Integral

import numpy as np
import torch


@dataclass(frozen=True)
class DilatedEdge:
    """Public left-to-right edge and its right-endpoint state address."""

    left: int
    right: int
    block: int
    residue: int


def dilated_state(block: int, residue: int, key: int, states: int) -> int:
    """Derive a fresh domain-separated PCG64 state for one public address."""
    block = _integer(block, "block", 0)
    residue = _integer(residue, "residue", 0)
    key = _integer(key, "key")
    states = _integer(states, "states", 2)
    payload = f"dilated-state:{key}:{block}:{residue}".encode("ascii")
    seed = int.from_bytes(hashlib.blake2b(payload).digest(), "little")
    return int(np.random.default_rng(seed).integers(states))


def dilated_edges(
    generated_length: int,
    prompt_length: int,
    blocks: Sequence[tuple[int, int, int]],
    stride: int = 5,
) -> tuple[DilatedEdge, ...]:
    """Build the forest with generated origin zero and negative prompt."""
    generated_length = _integer(generated_length, "generated_length", 1)
    prompt_length = _integer(prompt_length, "prompt_length", 0)
    stride = _integer(stride, "stride", 1)
    previous_hi, previous_block = 0, -1
    edges = []
    for block, lo, hi in blocks:
        block = _integer(block, "block", 0)
        lo = _integer(lo, "lo", 0)
        hi = _integer(hi, "hi", 1)
        if (
            block <= previous_block
            or lo != previous_hi
            or not lo < hi <= generated_length
        ):
            raise ValueError("invalid public dilation blocks")
        edges.extend(
            DilatedEdge(right - stride, right, block, right % stride)
            for right in range(lo, hi)
            if right - stride >= -prompt_length
        )
        previous_hi, previous_block = hi, block
    if previous_hi != generated_length:
        raise ValueError("public blocks must cover the generation budget")
    return tuple(edges)


def dilated_span(
    selected: Sequence[int],
    *,
    generated_length: int,
    prompt_length: int,
    blocks: Sequence[tuple[int, int, int]],
    stride: int = 5,
) -> tuple[DilatedEdge, ...]:
    """Extend selected tokens to public neighbours without reconnection."""
    positions = {_integer(pos, "selected position", 0) for pos in selected}
    if (
        not positions
        or len(positions) != len(selected)
        or max(positions) >= generated_length
    ):
        raise ValueError("selected positions must be unique and in budget")
    return tuple(
        edge
        for edge in dilated_edges(
            generated_length, prompt_length, blocks, stride
        )
        if edge.left in positions or edge.right in positions
    )


def _integer(value: int, name: str, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{name} must be an integer")
    value = int(value)
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}")
    return value


def side_state(address: int, key: int, states: int) -> int:
    """Return the zero-based PCG64 state at a block or token address.

    The seed rule matches the block/position rule of the research reference.
    Sampling seeds do not participate in secret derivation.
    """
    address = _integer(address, "address", 0)
    key = _integer(key, "key")
    states = _integer(states, "states", 2)
    seed = abs(15485863 * (address + 1) + 32452867 * key)
    rng = np.random.default_rng(seed % (2**63 - 1))
    return int(rng.integers(states))


def _splitmix64(value: torch.Tensor) -> torch.Tensor:
    """Reference signed-int64 wrapping mixer (arithmetic right shifts)."""
    value = value + 0x9E3779B97F4A7C15
    value = (value ^ (value >> 30)) * 0xBF58476D1CE4E5B9
    value = (value ^ (value >> 27)) * 0x94D049BB133111EB
    return value ^ (value >> 31)


def _pair_table(
    child: torch.Tensor,
    parent: torch.Tensor,
    states: int,
) -> torch.Tensor:
    """Token-pair-v1 with sample std (correction=1), as in the reference."""
    phase = torch.arange(states, device=child.device, dtype=torch.int64)
    hashed = _splitmix64(child[:, None, None] * 999983 + 0x47524D5041495231)
    hashed = _splitmix64(hashed ^ (parent[None, :, None] * 1000003))
    hashed = _splitmix64(hashed ^ (phase * 0x2545F4914F6CDD1D))
    uniform = ((hashed & ((1 << 53) - 1)).double() + 0.5) / 2**53
    raw = torch.exp(torch.erfinv(2 * uniform - 1) * math.sqrt(2))
    return (raw - raw.mean(dim=-1, keepdim=True)) / (
        raw.std(dim=-1, keepdim=True) + 1e-12
    )


def _token_table(tokens: torch.Tensor, states: int) -> torch.Tensor:
    """PCG64 lognormal HW rows, with population-standard-deviation scaling."""
    rows = []
    for token in tokens.detach().cpu().tolist():
        rng = np.random.default_rng((token * 999983) % (2**63 - 1))
        raw = rng.lognormal(0, 1, states)
        rows.append((raw - raw.mean()) / (raw.std() + 1e-12))
    return torch.as_tensor(
        np.stack(rows),
        dtype=torch.float64,
        device=tokens.device,
    )


def _score_inputs(token: int, state: int, states: int) -> tuple[int, int, int]:
    token = _integer(token, "token_id", 0)
    states = _integer(states, "states", 2)
    state = _integer(state, "state", 0)
    if state >= states:
        raise ValueError("state must be less than states")
    return token, state, states


def token_reward(token_id: int, state: int, states: int) -> float:
    """Raw HW generation reward, before support-dependent normalization."""
    token_id, state, states = _score_inputs(token_id, state, states)
    return float(_token_table(torch.tensor([token_id]), states)[0, state])


def pair_reward(
    child_token: int,
    parent_token: int,
    state: int,
    states: int,
) -> float:
    """Raw ordered token-pair generation reward, before normalization."""
    child_token, state, states = _score_inputs(child_token, state, states)
    parent_token = _integer(parent_token, "parent_token", 0)
    table = _pair_table(
        torch.tensor([child_token]),
        torch.tensor([parent_token]),
        states,
    )
    return float(table[0, 0, state])


def parent_map(count: int, topology: str) -> tuple[int, dict[int, int]]:
    """Reference oriented trees: right-root chain or lower-middle root."""
    count = _integer(count, "count", 1)
    if topology == "chain":
        return count - 1, {node: node + 1 for node in range(count - 1)}
    if topology == "middle_star":
        root = (count - 1) // 2
        return root, {node: root for node in range(count) if node != root}
    if topology != "balanced":
        raise ValueError("topology must be chain, balanced or middle_star")
    parents: dict[int, int] = {}

    def build(lo: int, hi: int, parent: int | None = None) -> int:
        node = (lo + hi - 1) // 2
        if parent is not None:
            parents[node] = parent
        if lo < node:
            build(lo, node, node)
        if node + 1 < hi:
            build(node + 1, hi, node)
        return node

    return build(0, count), parents
