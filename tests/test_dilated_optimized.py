"""Exact finite-iterate, independent oracle, and CUDA replay checks."""

from __future__ import annotations

import itertools
import math
import time
import warnings
from collections.abc import Iterator
from dataclasses import replace
from typing import Any

import pytest
import torch
from test_dilated_transport import _conditional, _oracle

from watermarking.dilated_optimized import BoundaryForestLaw
from watermarking.dilated_transport import DilatedLaw, fit_dilated
from watermarking.scores import DilatedEdge, dilated_span
from watermarking.transport import TransportConfig

Case = tuple[
    dict[int, torch.Tensor],
    dict[int, torch.Tensor],
    dict[int, int],
    tuple[DilatedEdge, ...],
]


@pytest.fixture(scope="module", autouse=True)
def _single_cpu_thread() -> Iterator[None]:
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


def _row(*values: float) -> torch.Tensor:
    return torch.tensor(values, dtype=torch.float64)


def _case(stride: int, layout: str) -> Case:
    if layout == "full":
        selected = {i: _row(0.6, 0.4) for i in range(8, 16)}
        blocks = [(0, 0, 16), (1, 16, 24)]
        prompt = 8
    elif layout == "bridge":
        selected = {0: _row(0.6, 0.4), 2 * stride: _row(0.3, 0.7)}
        blocks = [(0, 0, 4 * stride)]
        prompt = stride
    elif layout == "boundary":
        selected = {
            stride: _row(0.6, 0.4),
            2 * stride: _row(0.3, 0.7),
        }
        blocks = [(0, 0, 3 * stride), (1, 3 * stride, 4 * stride)]
        prompt = stride
    else:
        raise AssertionError(layout)
    edges = dilated_span(
        list(selected),
        generated_length=blocks[-1][2],
        prompt_length=prompt,
        blocks=blocks,
        stride=stride,
    )
    neighbours = {p for e in edges for p in (e.left, e.right)} - (
        selected.keys()
    )
    fixed = {p: p + 20 for p in neighbours if p < min(selected)}
    latent = {
        p: _row(0.1, 0.2, 0.0, 0.7) for p in neighbours if p not in fixed
    }
    return selected, latent, fixed, edges


def _fit(
    law_type: type[DilatedLaw],
    case: Case,
    config: TransportConfig,
    **kwargs: Any,
) -> DilatedLaw:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return law_type(*case, config=config, **kwargs).fit()


def _assert_same(
    old: DilatedLaw,
    new: DilatedLaw,
    *,
    audit_states: bool = True,
) -> None:
    assert new.iterations == old.iterations
    assert new.addresses == old.addresses
    assert new.counts == old.counts
    for actual, expected in (
        (new.scalings, old.scalings),
        (new.log_state, old.log_state),
        (new.marginals(), old.marginals()),
    ):
        torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)
    for key in (0, 42):
        sample = old.sample(
            key, torch.Generator(device=old.device).manual_seed(7)
        )
        torch.testing.assert_close(
            new.log_prob(sample, key),
            old.log_prob(sample, key),
            atol=1e-10,
            rtol=1e-9,
        )
    if not audit_states:
        return
    for lo, hi, indices in new._chunks():
        _, _, z = new._messages(indices)
        for batch, count in enumerate(new.counts):
            end = min(count, hi)
            if lo < end:
                mass = (
                    z[batch, : end - lo] + new.log_state[batch, lo:end]
                ).exp()
                torch.testing.assert_close(
                    mass,
                    torch.full_like(mass, 1 / count),
                    atol=1e-12,
                    rtol=1e-12,
                )


@pytest.mark.parametrize("stride", [1, 3, 5, 7])
@pytest.mark.parametrize("iterations", [1, 2, 2000])
@pytest.mark.parametrize("layout", ["full", "bridge", "boundary"])
def test_finite_iterates_and_convergence_match_reference(
    stride: int,
    iterations: int,
    layout: str,
) -> None:
    case = _case(stride, layout)
    config = TransportConfig(
        states=3,
        cap=2,
        epsilon=0.7,
        max_iter=iterations,
        tolerance=1e-10,
    )
    old = _fit(DilatedLaw, case, config, state_chunk=2)
    new = _fit(BoundaryForestLaw, case, config, state_chunk=2)
    _assert_same(old, new)
    if iterations == 2000:
        assert new.diagnostics()["converged"]
    assert new.diagnostics()["message_state_lanes"] == 3
    assert new.diagnostics()["joint_secret_constraint_preserved"]
    for pos, row in case[1].items():
        assert len(new.supports[pos]) == int((row > 0).sum())


@pytest.mark.parametrize("stride", [1, 3, 5, 7])
@pytest.mark.parametrize("layout", ["bridge", "boundary"])
@pytest.mark.parametrize("temperature", [0.5, 1.0, 2.0])
def test_independent_cartesian_conditional_oracle(
    stride: int,
    layout: str,
    temperature: float,
) -> None:
    case = _case(stride, layout)
    config = TransportConfig(
        states=3,
        cap=2,
        epsilon=0.7,
        tolerance=1e-10,
        max_iter=2000,
        output_temperature=temperature,
    )
    ids, addresses, joint = _oracle(*case, config)
    law = _fit(BoundaryForestLaw, case, config)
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


@pytest.mark.parametrize("iterations", [1, 2, 2000])
def test_singletons_ragged_disconnected_and_mixed_axis_counts(
    iterations: int,
) -> None:
    selected = {
        p: _row(0.6, 0.4) if p != 25 else _row(0.2, 0.3, 0.5)
        for p in (1, 20, 25, 30)
    }
    edges = dilated_span(
        list(selected),
        generated_length=64,
        prompt_length=5,
        blocks=[(0, 0, 32), (1, 32, 64)],
    )
    case = (
        selected,
        {35: _row(0.2, 0.0, 0.8)},
        {-4: 8, 6: 9, 15: 10},
        edges,
    )
    config = TransportConfig(
        states=3,
        epsilon=0.7,
        max_iter=iterations,
        tolerance=1e-10,
    )
    old = _fit(DilatedLaw, case, config)
    new = _fit(BoundaryForestLaw, case, config)
    _assert_same(old, new)
    assert sorted(new.counts) == [3, 9]
    case = ({0: _row(0.6, 0.4), 1: _row(1.0)}, {}, {}, ())
    _assert_same(
        _fit(DilatedLaw, case, config),
        _fit(BoundaryForestLaw, case, config),
    )


def test_dispatch_warning_sampling_and_cpu_cuda_graph_rejection() -> None:
    case = _case(3, "boundary")
    config = TransportConfig(states=3, max_iter=1, tolerance=1e-15)
    with pytest.warns(RuntimeWarning, match="retaining the last iterate"):
        result = fit_dilated(*case, config=config, key=42, seed=7)
    diagnostics = result.diagnostics
    assert not diagnostics["converged"]
    assert diagnostics["backend"] == "torch"
    assert diagnostics["graph_replays"] == 0
    assert diagnostics["message_state_lanes"] == 3
    assert diagnostics["support_token_ids"]
    assert all(t in (0, 1) for t in result.token_ids)
    assert math.isfinite(diagnostics["residual"])
    with pytest.raises(ValueError, match="cuda_graph"):
        fit_dilated(
            *case,
            config=replace(config, backend="cuda_graph"),
            key=42,
            seed=7,
        )
    with pytest.raises(ValueError, match="unsupported"):
        DilatedLaw(*case, config=replace(config, backend="cuda_graph"))


def test_resource_guards_invalid_inputs_and_unsupported_geometry() -> None:
    case = _case(3, "boundary")
    config = TransportConfig(states=3)
    base = DilatedLaw(*case, config=config)
    with pytest.raises(MemoryError, match="no supports or secret axes"):
        BoundaryForestLaw(*case, config=config, max_bytes=base.estimated_bytes)
    with pytest.raises(ValueError, match="boolean"):
        BoundaryForestLaw(*case, config=config, use_cuda_graph=1)
    with pytest.raises(ValueError, match="probabilities"):
        BoundaryForestLaw(
            {0: _row(float("nan"), 1.0)}, {}, {}, (), config=config
        )
    selected = {p: _row(0.6, 0.4) for p in range(3)}
    edges = (
        DilatedEdge(-1, 0, 0, 0),
        DilatedEdge(0, 1, 1, 0),
        DilatedEdge(1, 2, 2, 0),
    )
    with pytest.raises(ValueError, match="at most two"):
        BoundaryForestLaw(selected, {}, {-1: 9}, edges, config=config)
    with pytest.raises(ValueError, match="internal pair"):
        BoundaryForestLaw(
            selected,
            {},
            {-1: 9},
            (edges[0], edges[1], DilatedEdge(1, 2, 1, 0)),
            config=config,
        )
    with pytest.raises(ValueError, match="not a terminal unary"):
        BoundaryForestLaw(
            {0: _row(0.6, 0.4), 2: _row(0.3, 0.7)},
            {},
            {-1: 9, 1: 8, 3: 7},
            (
                DilatedEdge(-1, 0, 0, 0),
                DilatedEdge(0, 1, 1, 0),
                DilatedEdge(1, 2, 1, 0),
                DilatedEdge(2, 3, 1, 0),
            ),
            config=config,
        )


def test_nonfinite_iteration_errors_instead_of_sampling() -> None:
    law = BoundaryForestLaw(
        *_case(3, "boundary"), config=TransportConfig(states=3)
    )
    law.scalings[0, 0, 0] = torch.inf
    with pytest.raises(FloatingPointError, match="non-finite"):
        law.fit()


def _default_case(device: str, vocabulary: int = 257) -> Case:
    row = torch.full((20,), 0.05, dtype=torch.float64, device=device)
    selected = {p: row for p in range(32)}
    edges = dilated_span(
        list(selected),
        generated_length=64,
        prompt_length=5,
        blocks=[(0, 0, 32), (1, 32, 64)],
    )
    latent = {
        p: torch.full(
            (vocabulary,),
            1 / vocabulary,
            dtype=torch.float64,
            device=device,
        )
        for p in range(32, 37)
    }
    return selected, latent, {p: 9 for p in range(-5, 0)}, edges


def test_default_s256_cap20_boundary_cpu_performance() -> None:
    case = _default_case("cpu")
    start = time.perf_counter()
    law = _fit(
        BoundaryForestLaw,
        case,
        TransportConfig(max_iter=3, tolerance=1e-12),
        state_chunk=256,
        neighbour_chunk=256,
    )
    elapsed = time.perf_counter() - start
    diagnostics = law.diagnostics()
    print(
        {
            "boundary_cpu_seconds": elapsed,
            "estimated_workspace_bytes": law.estimated_bytes,
            "iterations": law.iterations,
            "residual": diagnostics["residual"],
            "state_tuples_per_chain": law.counts,
            "message_state_lanes": diagnostics["message_state_lanes"],
        }
    )
    assert law.counts == [65536] * 5
    assert law.log_state.shape == (5, 65536)
    assert diagnostics["message_state_lanes"] == 256
    assert diagnostics["bp_transitions"] > 0
    assert all(len(law.supports[p]) == 257 for p in case[1])
    sample = law.sample(42, torch.Generator().manual_seed(7))
    assert len(sample) == 32
    assert torch.isfinite(law.log_prob(sample, 42))
    assert elapsed < 120


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)
@pytest.mark.parametrize("stride", [1, 3, 5, 7])
@pytest.mark.parametrize("iterations", [1, 2, 2000])
@pytest.mark.parametrize("layout", ["full", "bridge", "boundary"])
def test_cuda_graph_reference_parity_and_replays(
    stride: int,
    iterations: int,
    layout: str,
) -> None:
    selected, latent, fixed, edges = _case(stride, layout)
    case = (
        {p: row.cuda() for p, row in selected.items()},
        {p: row.cuda() for p, row in latent.items()},
        fixed,
        edges,
    )
    config = TransportConfig(
        states=3,
        epsilon=0.7,
        max_iter=iterations,
        tolerance=1e-10,
    )
    old = _fit(DilatedLaw, case, config)
    eager = _fit(BoundaryForestLaw, case, config)
    captured = _fit(BoundaryForestLaw, case, config, use_cuda_graph=True)
    _assert_same(old, eager)
    _assert_same(old, captured)
    diagnostics = captured.diagnostics()
    assert diagnostics["backend"] == "cuda_graph"
    assert diagnostics["cuda_graph_enabled"]
    assert diagnostics["graph_replays"] == captured.iterations > 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        result = fit_dilated(
            *case,
            config=replace(config, backend="cuda_graph"),
            key=42,
            seed=7,
        )
    assert result.diagnostics["graph_replays"] > 0


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)
@pytest.mark.parametrize("iterations", [1, 2, 300])
def test_cuda_graph_default_full_budget_boundary_parity(
    iterations: int,
) -> None:
    case = _default_case("cuda")
    config = TransportConfig(max_iter=iterations)
    eager = _fit(
        BoundaryForestLaw,
        case,
        config,
        state_chunk=512,
        neighbour_chunk=256,
    )
    graph = _fit(
        BoundaryForestLaw,
        case,
        config,
        state_chunk=512,
        neighbour_chunk=256,
        use_cuda_graph=True,
    )
    _assert_same(eager, graph, audit_states=False)
    diagnostics = graph.diagnostics()
    assert diagnostics["graph_replays"] == graph.iterations > 0
    assert diagnostics["cuda_graph_enabled"]
    assert diagnostics["backend"] == "cuda_graph"
    assert diagnostics["state_tuples_per_chain"] == [65536] * 5
    assert diagnostics["message_state_lanes"] == 256
    assert diagnostics["joint_secret_constraint_preserved"]
    assert diagnostics["converged"] == (
        diagnostics["residual"] <= config.tolerance
    )
    assert math.isfinite(diagnostics["residual"])
    print(diagnostics)
    sample = graph.sample(42, torch.Generator(device="cuda").manual_seed(7))
    assert len(sample) == 32
    assert torch.isfinite(graph.log_prob(sample, 42))


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)
def test_cuda_graph_s256_full_vocabulary_latent_resource_gate() -> None:
    selected = {
        30: torch.full((20,), 0.05, dtype=torch.float64, device="cuda")
    }
    latent = {
        35: torch.full(
            (126349,), 1 / 126349, dtype=torch.float64, device="cuda"
        )
    }
    fixed = {25: 9}
    edges = dilated_span(
        list(selected),
        generated_length=64,
        prompt_length=5,
        blocks=[(0, 0, 32), (1, 32, 64)],
    )
    law = _fit(
        BoundaryForestLaw,
        (selected, latent, fixed, edges),
        TransportConfig(max_iter=1),
        use_cuda_graph=True,
        state_chunk=512,
        neighbour_chunk=256,
    )
    diagnostics = law.diagnostics()
    assert law.counts == [65536]
    assert len(law.supports[35]) == 126349
    assert len(law.supports[30]) == 20
    assert diagnostics["graph_replays"] == 1
    assert diagnostics["cuda_graph_enabled"]
    assert math.isfinite(diagnostics["residual"])
    sample = law.sample(42, torch.Generator(device="cuda").manual_seed(7))
    assert torch.isfinite(law.log_prob(sample, 42))
    print(diagnostics)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is unavailable"
)
def test_cuda_capture_guard_has_no_eager_fallback() -> None:
    selected, latent, fixed, edges = _case(3, "boundary")
    case = (
        {p: row.cuda() for p, row in selected.items()},
        {p: row.cuda() for p, row in latent.items()},
        fixed,
        edges,
    )
    law = BoundaryForestLaw(
        *case,
        config=TransportConfig(states=5),
        state_chunk=1,
        use_cuda_graph=True,
    )
    with pytest.raises(MemoryError, match="no truncation or fallback"):
        law.fit()
    assert law.graph_replays == 0
