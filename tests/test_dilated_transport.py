"""Standalone forest copy checks against a test-local Cartesian oracle."""

from __future__ import annotations

import itertools
import math
import os
import time
from collections.abc import Mapping, Sequence
from pathlib import Path

import pytest
import torch

from watermarking.dilated_transport import DilatedLaw, fit_dilated
from watermarking.scores import (
    DilatedEdge,
    _pair_table,
    dilated_span,
    dilated_state,
    pair_reward,
)
from watermarking.transport import TransportConfig


def _row(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _process_memory_kib() -> dict[str, int]:
    return {
        fields[0].rstrip(":"): int(fields[1])
        for line in Path("/proc/self/status").read_text().splitlines()
        if (fields := line.split())[0] in ("VmRSS:", "VmHWM:")
    }


def _span(
    selected: Mapping[int, torch.Tensor],
    blocks: Sequence[tuple[int, int, int]],
    prompt: int = 5,
    stride: int = 5,
) -> tuple[DilatedEdge, ...]:
    return dilated_span(
        list(selected),
        generated_length=blocks[-1][2],
        prompt_length=prompt,
        blocks=blocks,
        stride=stride,
    )


def _oracle(
    selected: Mapping[int, torch.Tensor],
    latent: Mapping[int, torch.Tensor],
    fixed: Mapping[int, int],
    edges: Sequence[DilatedEdge],
    config: TransportConfig,
) -> tuple[dict[int, list[int]], list[tuple[int, int]], torch.Tensor]:
    positions = sorted(selected)
    variables = [*positions, *sorted(latent)]
    ids: dict[int, list[int]] = {}
    targets = []
    for pos in positions:
        row = selected[pos]
        tokens = sorted(range(len(row)), key=lambda t: -float(row[t]))
        retained = []
        mass = 0.0
        for token in tokens:
            if row[token] <= 0 or mass >= config.top_p:
                break
            retained.append(token)
            mass += float(row[token])
        if config.cap:
            retained = retained[: config.cap]
        ids[pos] = retained
        target = row[retained]
        targets.append(target / target.sum())
    for pos, row in latent.items():
        ids[pos] = [t for t in range(len(row)) if row[t] > 0]
    ids.update({pos: [token] for pos, token in fixed.items()})
    addresses = sorted({(edge.block, edge.residue) for edge in edges})
    phases = list(
        itertools.product(range(config.states), repeat=len(addresses))
    )
    coordinates = list(
        itertools.product(*(range(len(ids[pos])) for pos in variables))
    )
    coordinate_tensor = torch.tensor(coordinates, dtype=torch.long)
    phase_tensor = torch.tensor(phases, dtype=torch.long)
    reward = torch.zeros(len(coordinates), len(phases), dtype=torch.float64)
    for edge in edges:
        table = _pair_table(
            torch.tensor(ids[edge.right]),
            torch.tensor(ids[edge.left]),
            config.states,
        )
        span = float(table.max() - table.min())
        table = (table - table.max()) / (span if span else 1)
        choices = [
            coordinate_tensor[:, variables.index(pos)]
            if pos in variables
            else torch.zeros(len(coordinates), dtype=torch.long)
            for pos in (edge.right, edge.left)
        ]
        phase = phase_tensor[:, addresses.index((edge.block, edge.residue))]
        reward += table[choices[0][:, None], choices[1][:, None], phase]
    shape = [len(ids[pos]) for pos in variables] + [len(phases)]
    kernel = (reward / config.epsilon).reshape(shape)
    # Selected counting measure; each latent model prior enters exactly once.
    for axis in reversed(range(len(positions), len(variables))):
        pos = variables[axis]
        view = [1] * kernel.ndim
        view[axis] = len(ids[pos])
        kernel = torch.logsumexp(
            kernel + latent[pos][ids[pos]].log().reshape(view), dim=axis
        )
    targets.append(
        torch.full((len(phases),), 1 / len(phases), dtype=torch.float64)
    )
    for _ in range(5000):
        for axis, target in enumerate(targets):
            other = tuple(d for d in range(kernel.ndim) if d != axis)
            marginal = kernel.logsumexp(other)
            view = [1] * kernel.ndim
            view[axis] = len(target)
            kernel += (target.log() - marginal).reshape(view)
        joint = kernel.exp()
        errors = [
            (
                joint.sum(tuple(d for d in range(joint.ndim) if d != axis))
                - target
            )
            .abs()
            .max()
            for axis, target in enumerate(targets)
        ]
        if max(map(float, errors)) < 1e-12:
            return ids, addresses, joint
    raise AssertionError("test-local oracle did not converge")


def _conditional(
    joint: torch.Tensor,
    addresses: list[tuple[int, int]],
    key: int,
    states: int,
    temperature: float = 1.0,
) -> torch.Tensor:
    index = 0
    for block, residue in addresses:
        index = index * states + dilated_state(block, residue, key, states)
    values = joint[..., index].pow(1 / temperature)
    return values / values.sum()


def _compare(
    selected: Mapping[int, torch.Tensor],
    latent: Mapping[int, torch.Tensor],
    fixed: Mapping[int, int],
    edges: Sequence[DilatedEdge],
    *,
    cap: int = 20,
    top_p: float = 1.0,
    chunk: int = 3,
    temperature: float = 1.0,
) -> DilatedLaw:
    config = TransportConfig(
        states=3,
        cap=cap,
        top_p=top_p,
        epsilon=0.7,
        max_iter=2000,
        tolerance=1e-10,
        output_temperature=temperature,
    )
    ids, addresses, joint = _oracle(selected, latent, fixed, edges, config)
    law = DilatedLaw(
        selected,
        latent,
        fixed,
        edges,
        config=config,
        state_chunk=chunk,
        neighbour_chunk=7,
    ).fit()
    for key in (0, 42):
        expected = _conditional(
            joint, addresses, key, config.states, temperature
        )
        actual = torch.stack(
            [
                law.log_prob(
                    dict(zip(law.positions, tokens, strict=True)), key
                ).exp()
                for tokens in itertools.product(
                    *(ids[p] for p in law.positions)
                )
            ]
        ).reshape(expected.shape)
        torch.testing.assert_close(actual, expected, atol=2e-8, rtol=2e-7)
    marginals = law.marginals()
    for pos, (batch, node) in law.lookup.items():
        torch.testing.assert_close(
            marginals[batch, node],
            law.targets[batch, node],
            atol=config.tolerance,
            rtol=0,
        )
        assert law.supports[pos].tolist() == ids[pos]
    # Full secret tuples, not just individual secret coordinates, are uniform.
    for lo, hi, indices in law._chunks():
        _, _, log_z = law._messages(indices)
        for batch, count in enumerate(law.counts):
            end = min(hi, count)
            if lo < end:
                mass = (
                    log_z[batch, : end - lo] + law.log_state[batch, lo:end]
                ).exp()
                torch.testing.assert_close(
                    mass,
                    torch.full_like(mass, 1 / count),
                    atol=1e-12,
                    rtol=1e-12,
                )
    return law


def test_five_residues_and_oracle_parity() -> None:
    selected = {i: _row(0.4, 0.6) for i in range(5)}
    fixed = {i: i + 10 for i in range(-5, 0)}
    latent = {i: _row(0.2, 0.3, 0.5) for i in range(5, 10)}
    law = _compare(selected, latent, fixed, _span(selected, [(0, 0, 10)]))
    assert law.base.shape[0] == 5
    assert law.diagnostics()["edges"] == 10
    assert law.diagnostics()["components"] == 5


@pytest.mark.parametrize("chunk", [1, 64])
def test_cross_block_two_states_and_shared_latent(chunk: int) -> None:
    selected = {25: _row(0.6, 0.4), 30: _row(0.45, 0.55)}
    latent = {35: _row(0.1, 0.2, 0.7)}
    fixed = {20: 8}
    law = _compare(
        selected,
        latent,
        fixed,
        _span(selected, [(0, 0, 32), (1, 32, 64)]),
        chunk=chunk,
    )
    assert law.addresses == [[(0, 0), (1, 0)]]
    assert law.counts == [9]
    selected = {0: _row(0.6, 0.4), 10: _row(0.3, 0.7)}
    _compare(
        selected,
        {5: _row(0.2, 0.3, 0.5)},
        {-5: 9, 15: 10},
        _span(selected, [(0, 0, 16)]),
        chunk=chunk,
    )


def test_residues_with_different_state_axis_counts() -> None:
    selected = {1: _row(0.45, 0.55), 30: _row(0.45, 0.55)}
    law = _compare(
        selected,
        {35: _row(0.1, 0.9)},
        {-4: 8, 6: 9, 25: 10},
        _span(selected, [(0, 0, 32), (1, 32, 64)]),
    )
    assert sorted(law.counts) == [3, 9]
    assert set(law.sample(42, torch.Generator().manual_seed(7))) == {1, 30}


def test_four_axes_at_boundary_no_reconnection() -> None:
    selected = {30: _row(0.45, 0.55), 31: _row(0.45, 0.55)}
    law = _compare(
        selected,
        {35: _row(0.2, 0.8), 36: _row(0.7, 0.3)},
        {25: 8, 26: 9},
        _span(selected, [(0, 0, 32), (1, 32, 64)]),
    )
    assert law.counts == [9, 9]
    assert law.diagnostics()["secret_axis_count"] == 4
    assert law.diagnostics()["components"] == 2


@pytest.mark.parametrize("boundary", [False, True])
def test_fixed_bridge_cuts_tokens_not_shared_secret(boundary: bool) -> None:
    selected = {0: _row(0.45, 0.55), 10: _row(0.3, 0.7)}
    blocks = [(0, 0, 6), (1, 6, 16)] if boundary else [(0, 0, 16)]
    law = _compare(
        selected, {}, {-5: 9, 5: 8, 15: 10}, _span(selected, blocks)
    )
    assert law.diagnostics()["components"] == 2
    assert law.counts == ([9] if boundary else [3])


def test_edgeless_singletons() -> None:
    selected = {i: _row(0.45, 0.55) for i in range(5)}
    law = _compare(selected, {}, {}, _span(selected, [(0, 0, 5)], prompt=0))
    assert not law.edges
    torch.testing.assert_close(
        law.log_prob(dict.fromkeys(range(5), 0), 42).exp(),
        torch.tensor(0.45**5, dtype=torch.float64),
    )


def test_latent_support_not_capped_zeros_excluded_anchors_immutable() -> None:
    selected = {0: _row(0.6, 0.4)}
    latent = {5: _row(0.1, 0.2, 0, 0.7)}
    original = latent[5].clone()
    fixed = {-5: 11}
    law = _compare(
        selected,
        latent,
        fixed,
        _span(selected, [(0, 0, 6)]),
        cap=1,
        top_p=0.5,
    )
    assert law.supports[0].tolist() == [0]
    assert law.supports[5].tolist() == [0, 1, 3]
    assert fixed == {-5: 11}
    torch.testing.assert_close(latent[5], original)
    assert law.sample(42, torch.Generator().manual_seed(1)) == {0: 0}


def test_large_full_latent_bridge_is_streamed() -> None:
    selected = {0: _row(0.6, 0.4), 10: _row(0.3, 0.7)}
    law = _compare(
        selected,
        {5: torch.full((257,), 1 / 257, dtype=torch.float64)},
        {-5: 9, 15: 8},
        _span(selected, [(0, 0, 16)]),
        cap=2,
    )
    assert law.base.shape[-1] == 2
    assert law.supports[5].numel() == 257


@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_whole_conditional_temperature_and_sample_law(
    temperature: float,
) -> None:
    selected = {0: _row(0.4, 0.6), 5: _row(0.7, 0.3)}
    law = _compare(
        selected,
        {10: _row(0.1, 0.2, 0.7)},
        {-5: 8},
        _span(selected, [(0, 0, 6), (1, 6, 11)]),
        temperature=temperature,
    )
    expected = torch.stack(
        [
            law.log_prob({0: a, 5: b}, 42).exp()
            for a, b in itertools.product(range(2), repeat=2)
        ]
    )
    counts = torch.zeros(4, dtype=torch.float64)
    generator = torch.Generator().manual_seed(101)
    for _ in range(1500):
        assignment = law.sample(42, generator)
        counts[2 * assignment[0] + assignment[5]] += 1
    torch.testing.assert_close(
        counts / counts.sum(), expected, atol=0.045, rtol=0
    )
    assert law.diagnostics()["marginal_preservation_at_temperature_one"] == (
        temperature == 1
    )


def test_public_address_and_reward_parity_custom_stride() -> None:
    selected = {2: _row(0.6, 0.4), 4: _row(0.3, 0.7)}
    edges = _span(selected, [(4, 0, 5), (9, 5, 8)], prompt=2, stride=2)
    law = _compare(selected, {6: _row(0.2, 0.8)}, {0: 11}, edges)
    assert law.addresses == [[(4, 0), (9, 0)]]
    index = law._key_indices(42).item()
    assert index == (
        dilated_state(4, 0, 42, 3) * 3 + dilated_state(9, 0, 42, 3)
    )
    for edge in edges:
        raw = law._raw(edge, law.supports)
        for state in range(3):
            assert raw[0, 0, state].item() == pytest.approx(
                pair_reward(
                    int(law.supports[edge.right][0]),
                    int(law.supports[edge.left][0]),
                    state,
                    3,
                ),
                abs=1e-14,
            )


def test_wrapper_sorted_selected_seeded_and_json_safe() -> None:
    import json

    selected = {5: _row(0.4, 0.6), 0: _row(0.3, 0.7)}
    edges = _span(selected, [(0, 0, 11)])
    kwargs = {
        "config": TransportConfig(states=3, epsilon=0.7),
        "key": 42,
        "seed": 7,
    }
    fixed = {-5: 9, 10: 8}
    result = fit_dilated(selected, {}, fixed, edges, **kwargs)
    other = fit_dilated(selected, {}, fixed, edges[::-1], **kwargs)
    assert result.token_ids == other.token_ids
    assert result.diagnostics["positions"] == [0, 5]
    assert result.diagnostics["converged"]
    assert len(result.token_ids) == 2
    json.dumps(result.diagnostics, allow_nan=False)


def test_unsupported_modes_and_missing_neighbours_are_explicit() -> None:
    selected = {0: _row(0.4, 0.6)}
    edges = _span(selected, [(0, 0, 6)])
    for config, message in (
        (TransportConfig(normalization="joint"), "only Table"),
        (TransportConfig(backend="cuda_graph"), "cuda_graph"),
    ):
        with pytest.raises(ValueError, match=message):
            fit_dilated(
                selected,
                {5: _row(0.5, 0.5)},
                {-5: 1},
                edges,
                config=config,
                key=1,
                seed=2,
            )
    with pytest.raises(ValueError, match="missing public neighbour"):
        DilatedLaw(selected, {}, {-5: 1}, edges, config=TransportConfig())
    with pytest.raises(MemoryError, match="no supports or secret axes"):
        DilatedLaw(
            selected,
            {5: _row(0.5, 0.5)},
            {-5: 1},
            edges,
            config=TransportConfig(),
            max_bytes=1,
        )


def test_last_iterate_warning_and_safe_diagnostics() -> None:
    selected = {0: _row(0.4, 0.6), 5: _row(0.2, 0.8)}
    config = TransportConfig(states=3, max_iter=1, tolerance=1e-15)
    with pytest.warns(RuntimeWarning, match="retaining the last iterate"):
        result = fit_dilated(
            selected,
            {},
            {-5: 1},
            _span(selected, [(0, 0, 6)]),
            config=config,
            key=42,
            seed=1,
        )
    assert not result.diagnostics["converged"]
    assert result.diagnostics["iterations"] == 1
    assert math.isfinite(result.diagnostics["residual"])
    assert not result.diagnostics["marginal_preservation_at_temperature_one"]


@pytest.mark.parametrize(
    "edges, message",
    [
        ([DilatedEdge(-5, 0, 0, 1)], "residue"),
        ([DilatedEdge(-5, 0, 0, 0)] * 2, "duplicate"),
        ([DilatedEdge(5, 10, 0, 0)], "selected-incident"),
        ([DilatedEdge(-5, 0, 0, 0), DilatedEdge(0, 6, 1, 1)], "stride"),
    ],
)
def test_malformed_edges_rejected(
    edges: list[DilatedEdge],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        DilatedLaw(
            {0: _row(0.4, 0.6)},
            {},
            {-5: 7},
            edges,
            config=TransportConfig(states=3),
        )


@pytest.mark.parametrize(
    "cross_boundary",
    [
        False,
        pytest.param(
            True,
            marks=pytest.mark.skipif(
                os.environ.get("OTWM_RUN_SLOW") != "1",
                reason="enable OTWM_RUN_SLOW=1 for the full boundary test",
            ),
        ),
    ],
)
def test_default_s256_cap20_path7_plus_full_latent(
    cross_boundary: bool,
) -> None:
    row = torch.full((20,), 0.05, dtype=torch.float64)
    selected = {pos: row for pos in range(0, 32, 5)}
    latent = {35: torch.full((257,), 1 / 257, dtype=torch.float64)}
    blocks = [(0, 0, 32), (1, 32, 64)] if cross_boundary else [(0, 0, 36)]
    edges = _span(selected, blocks)
    start = time.perf_counter()
    law = DilatedLaw(
        selected,
        latent,
        {-5: 11},
        edges,
        config=TransportConfig(),
        state_chunk=512 if cross_boundary else 64,
    ).fit()
    elapsed = time.perf_counter() - start
    diagnostics = law.diagnostics()
    print(
        {
            "seconds": elapsed,
            "estimated_workspace_bytes": law.estimated_bytes,
            "iterations": law.iterations,
            "residual": law.residual,
            "state_residual": law.state_residual,
            "process_memory_kib": _process_memory_kib(),
        }
    )
    assert len(selected) == 7
    assert law.counts == [256**2 if cross_boundary else 256]
    assert law.supports[35].numel() == 257
    assert diagnostics["converged"]
    assert 1 < law.iterations <= 300
    assert len(law.sample(42, torch.Generator().manual_seed(7))) == 7


def test_default_s256_two_axes_full_latent_boundary() -> None:
    selected = {30: torch.full((20,), 0.05, dtype=torch.float64)}
    latent = {35: torch.full((257,), 1 / 257, dtype=torch.float64)}
    edges = _span(selected, [(0, 0, 32), (1, 32, 64)])
    start = time.perf_counter()
    law = DilatedLaw(
        selected,
        latent,
        {25: 9},
        edges,
        config=TransportConfig(),
        state_chunk=512,
    ).fit()
    print(
        {
            "boundary_seconds": time.perf_counter() - start,
            "iterations": law.iterations,
            "residual": law.residual,
            "estimated_workspace_bytes": law.estimated_bytes,
            "process_memory_kib": _process_memory_kib(),
        }
    )
    assert law.counts == [256**2]
    assert law.addresses == [[(0, 0), (1, 0)]]
    assert law.supports[35].numel() == 257
    assert law.diagnostics()["converged"]
    assert 1 < law.iterations <= 300


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires existing CUDA allocation"
)
def test_cuda_eager_matches_cpu() -> None:
    selected = {0: _row(0.4, 0.6), 5: _row(0.7, 0.3)}
    latent = {10: _row(0.1, 0.2, 0.7)}
    edges = _span(selected, [(0, 0, 6), (1, 6, 11)])
    config = TransportConfig(
        states=3, epsilon=0.7, max_iter=2000, tolerance=1e-10
    )
    cpu = DilatedLaw(selected, latent, {-5: 8}, edges, config=config).fit()
    gpu = DilatedLaw(
        {p: row.cuda() for p, row in selected.items()},
        {p: row.cuda() for p, row in latent.items()},
        {-5: 8},
        edges,
        config=config,
    ).fit()
    for a, b in itertools.product(range(2), repeat=2):
        torch.testing.assert_close(
            cpu.log_prob({0: a, 5: b}, 42),
            gpu.log_prob({0: a, 5: b}, 42).cpu(),
            atol=1e-8,
            rtol=1e-7,
        )


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="requires existing CUDA allocation",
)
def test_cuda_full_budget_cross_block_and_full_vocabulary_latent() -> None:
    device = "cuda"
    row = torch.full((20,), 0.05, dtype=torch.float64, device=device)
    selected = {position: row for position in range(0, 32, 5)}
    latent = {
        35: torch.full(
            (126349,),
            1 / 126349,
            dtype=torch.float64,
            device=device,
        ),
    }
    edges = _span(selected, [(0, 0, 32), (1, 32, 64)])
    law = DilatedLaw(
        selected,
        latent,
        {-5: 11},
        edges,
        config=TransportConfig(),
        state_chunk=512,
        neighbour_chunk=256,
    ).fit()
    diagnostics = law.diagnostics()
    assert law.counts == [256**2]
    assert law.supports[35].numel() == 126349
    assert math.isfinite(diagnostics["residual"])
    assert diagnostics["converged"] == (
        diagnostics["residual"] <= law.config.tolerance
    )
    assert diagnostics["convergence_policy"] == (
        "diagnostic_sample_final_finite_iterate"
    )
    assert (
        len(
            law.sample(
                42,
                torch.Generator(device=device).manual_seed(42),
            )
        )
        == 7
    )
