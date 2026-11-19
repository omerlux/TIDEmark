"""Cartesian oracles and distribution tests for the standalone transport."""

from __future__ import annotations

import itertools
import math
from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest
import torch

from watermarking import (
    TransportConfig,
    couple,
    pair_reward,
    parent_map,
    retained_probabilities,
    side_state,
    token_reward,
)
from watermarking.scores import (
    _pair_table,
    _token_table,
    dilated_edges,
    dilated_span,
    dilated_state,
)
from watermarking.transport import _normalize, _supports, _TreeFit

TOPOLOGIES = ("chain", "balanced", "middle_star")
CUDA = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="CUDA is unavailable",
)


def test_dilated_public_forest_and_future_block_ownership() -> None:
    blocks = [(0, 0, 32), (1, 32, 64), (2, 64, 70)]
    edges = dilated_edges(70, 6, blocks)
    assert len(edges) == 70
    assert all(edge.right - edge.left == 5 for edge in edges)
    assert all(edge.right >= 0 for edge in edges)
    lookup = {(e.left, e.right): (e.block, e.residue) for e in edges}
    assert lookup[-5, 0] == (0, 0)
    assert lookup[-4, 1] == (0, 1)
    assert lookup[27, 32] == (1, 2)
    assert lookup[32, 37] == (1, 2)
    assert lookup[62, 67] == (2, 2)
    span = dilated_span(
        [30, 31], generated_length=70, prompt_length=6, blocks=blocks
    )
    assert {(e.left, e.right) for e in span} == {
        (25, 30),
        (26, 31),
        (30, 35),
        (31, 36),
    }
    assert {(e.block, e.residue) for e in span} == {
        (0, 0),
        (0, 1),
        (1, 0),
        (1, 1),
    }
    assert (30, 31) not in lookup
    assert (0, 10) not in lookup
    short_prompt = dilated_edges(70, 2, blocks)
    assert [(e.left, e.right) for e in short_prompt[:2]] == [(-2, 3), (-1, 4)]
    configurable = dilated_edges(70, 6, blocks, stride=3)
    assert all(e.right - e.left == 3 for e in configurable)
    assert all(e.residue == e.right % 3 for e in configurable)


def test_dilated_state_addressing_is_domain_separated() -> None:
    import hashlib

    payload = b"dilated-state:42:1:2"
    seed = int.from_bytes(hashlib.blake2b(payload).digest(), "little")
    expected = int(np.random.default_rng(seed).integers(256))
    assert dilated_state(1, 2, 42, 256) == expected
    assert dilated_state(1, 2, 42, 256) == dilated_state(1, 2, 42, 256)
    assert TransportConfig().states == 256
    assert TransportConfig().cap == 20
    with pytest.raises(ValueError):
        dilated_state(-1, 2, 42, 256)


@pytest.mark.parametrize("stride", [0, -1, True, 2.5])
def test_dilated_invalid_stride_is_rejected(stride: int) -> None:
    with pytest.raises(ValueError, match="stride"):
        dilated_edges(8, 5, [(0, 0, 8)], stride)


def test_dilated_span_does_not_bridge_selected_gaps() -> None:
    edges = dilated_span(
        [0, 10],
        generated_length=16,
        prompt_length=5,
        blocks=[(0, 0, 16)],
    )
    assert {(e.left, e.right) for e in edges} == {
        (-5, 0),
        (0, 5),
        (5, 10),
        (10, 15),
    }
    with pytest.raises(ValueError, match="unique"):
        dilated_span(
            [0, 0],
            generated_length=16,
            prompt_length=5,
            blocks=[(0, 0, 16)],
        )
    with pytest.raises(ValueError, match="blocks"):
        dilated_edges(16, 5, [(0, 0, 8), (1, 9, 16)])


def test_dilated_transport_rejects_single_state_generation() -> None:
    row = torch.tensor([0.6, 0.4], dtype=torch.float64)
    with pytest.raises(ValueError, match="multi-state"):
        couple(
            row[None],
            [0],
            block_index=0,
            key=42,
            seed=42,
            config=TransportConfig(),
            topology="dilated",
        )


def _cartesian(
    nodes: list[torch.Tensor],
    edges: dict[int, torch.Tensor],
    parents: dict[int, int],
) -> tuple[torch.Tensor, list[tuple[int, ...]]]:
    coordinates = list(
        itertools.product(
            *(range(len(node)) for node in nodes),
            range(nodes[0].shape[1]),
        )
    )
    reward = []
    for coordinate in coordinates:
        state = coordinate[-1]
        value = sum(
            node[coordinate[index], state] for index, node in enumerate(nodes)
        )
        value = value + sum(
            edge[coordinate[child], coordinate[parents[child]], state]
            for child, edge in edges.items()
        )
        reward.append(value)
    return torch.stack(reward), coordinates


def _dense_ipf(
    reward: torch.Tensor,
    coordinates: list[tuple[int, ...]],
    targets: list[torch.Tensor],
    states: int,
    epsilon: float,
) -> torch.Tensor:
    coordinates_tensor = torch.tensor(
        coordinates,
        device=reward.device,
    )
    log_q = reward / epsilon
    all_targets = [
        *targets,
        reward.new_full((states,), 1 / states),
    ]
    for _ in range(2000):
        for axis, target in enumerate(all_targets):
            log_q = log_q - log_q.logsumexp(0)
            for value, probability in enumerate(target):
                mask = coordinates_tensor[:, axis] == value
                log_q[mask] += probability.log() - log_q[mask].logsumexp(0)
        q = log_q.softmax(0)
        error = max(
            float(
                (
                    torch.stack(
                        [
                            q[coordinates_tensor[:, axis] == value].sum()
                            for value in range(len(target))
                        ]
                    )
                    - target
                )
                .abs()
                .max()
            )
            for axis, target in enumerate(all_targets)
        )
        if error < 1e-12:
            return q
    raise AssertionError("dense oracle did not converge")


def _law(fit: _TreeFit, coordinates: list[tuple[int, ...]]) -> torch.Tensor:
    reward, _ = _cartesian(fit.nodes, fit.edges, fit.parents)
    for index, coordinate in enumerate(coordinates):
        reward[index] += (
            sum(
                scaling[coordinate[node]]
                for node, scaling in enumerate(fit.scalings)
            )
            + fit.state_scaling[coordinate[-1]]
        )
    return reward.softmax(0)


def _problem(
    topology: str,
    normalization: str,
    device: str = "cpu",
    count: int = 4,
) -> tuple[_TreeFit, TransportConfig]:
    config = TransportConfig(
        states=3,
        epsilon=0.4,
        max_iter=500,
        tolerance=1e-9,
        normalization=normalization,
    )
    indices = [
        torch.tensor([node, node + 7], device=device) for node in range(count)
    ]
    targets = [
        torch.tensor(
            [0.2 + node * 0.1, 0.8 - node * 0.1],
            dtype=torch.float64,
            device=device,
        )
        for node in range(count)
    ]
    root, parents = parent_map(count, topology)
    nodes = [target.new_zeros((2, config.states)) for target in targets]
    edges = {
        child: _pair_table(indices[child], indices[parent], config.states)
        for child, parent in parents.items()
    }
    nodes, edges = _normalize(nodes, edges, root, parents, normalization)
    return _TreeFit(
        [node / config.epsilon for node in nodes],
        {child: edge / config.epsilon for child, edge in edges.items()},
        targets,
        root,
        parents,
    ), config


def test_hw_joint_and_score_match_independent_numpy_sinkhorn():
    tokens = torch.tensor([13, 27, 89, 312])
    target = np.asarray([0.6, 0.25, 0.1, 0.05])
    states = 256
    rows = []
    for token in tokens.tolist():
        raw = np.random.default_rng(token * 999983).lognormal(0, 1, states)
        rows.append((raw - raw.mean()) / (raw.std() + 1e-12))
    reward = np.asarray(rows)
    cost = -reward
    cost = (cost - cost.min()) / (cost.max() - cost.min())
    kernel = np.exp(-cost / 0.03)
    state_target = np.full(states, 1 / states)
    right = np.ones(states)
    for _ in range(3000):
        left = target / (kernel @ right)
        right = state_target / (kernel.T @ left)
        plan = left[:, None] * kernel * right[None, :]
        if (
            max(
                np.max(np.abs(plan.sum(1) - target)),
                np.max(np.abs(plan.sum(0) - state_target)),
            )
            <= 1e-12
        ):
            break
    else:
        raise AssertionError("independent Sinkhorn did not converge")
    nodes, edges = _normalize(
        [_token_table(tokens, states)], {}, 0, {}, "table"
    )
    fit = _TreeFit(
        [nodes[0] / 0.03],
        edges,
        [torch.from_numpy(target)],
        0,
        {},
    )
    assert fit.solve(TransportConfig(max_iter=3000, tolerance=1e-10))[
        "converged"
    ]
    np.testing.assert_allclose(
        fit.beliefs()[0].exp().numpy(),
        plan,
        atol=1e-10,
        rtol=0,
    )
    for index, token in enumerate(tokens.tolist()):
        np.testing.assert_array_equal(
            [token_reward(token, state, states) for state in range(states)],
            reward[index],
        )


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("normalization", ("joint", "table"))
def test_tree_fit_matches_cartesian_oracle(
    topology: str,
    normalization: str,
) -> None:
    fit, config = _problem(topology, normalization)
    diagnostics = fit.solve(config)
    reward, coordinates = _cartesian(fit.nodes, fit.edges, fit.parents)
    oracle = _dense_ipf(
        reward,
        coordinates,
        fit.targets,
        config.states,
        1,
    )
    assert diagnostics["converged"]
    assert diagnostics["residual"] <= config.tolerance
    assert torch.allclose(_law(fit, coordinates), oracle, atol=1e-9, rtol=0)
    for node, belief in enumerate(fit.beliefs()):
        expected = torch.zeros_like(belief)
        for probability, coordinate in zip(oracle, coordinates, strict=True):
            expected[coordinate[node], coordinate[-1]] += probability
        assert torch.allclose(belief.exp(), expected, atol=1e-9, rtol=0)


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_ragged_fit_matches_cartesian(topology: str) -> None:
    config = TransportConfig(
        states=3,
        epsilon=0.4,
        tolerance=1e-9,
        max_iter=500,
    )
    targets = [
        torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor([0.6, 0.4], dtype=torch.float64),
        torch.tensor([0.8, 0.2], dtype=torch.float64),
    ]
    root, parents = parent_map(4, topology)
    tokens = [torch.arange(len(target)) for target in targets]
    nodes, edges = _normalize(
        [target.new_zeros((len(target), config.states)) for target in targets],
        {
            child: _pair_table(tokens[child], tokens[parent], config.states)
            for child, parent in parents.items()
        },
        root,
        parents,
        "joint",
    )
    fit = _TreeFit(
        [node / config.epsilon for node in nodes],
        {child: edge / config.epsilon for child, edge in edges.items()},
        targets,
        root,
        parents,
    )
    assert fit.solve(config)["residual"] <= config.tolerance
    reward, coordinates = _cartesian(fit.nodes, fit.edges, parents)
    expected = _dense_ipf(reward, coordinates, targets, config.states, 1)
    assert torch.allclose(
        _law(fit, coordinates),
        expected,
        atol=1e-9,
        rtol=0,
    )


@pytest.mark.parametrize("topology", TOPOLOGIES)
def test_joint_extrema_preserve_shared_state(topology: str) -> None:
    root, parents = parent_map(4, topology)
    generator = torch.Generator().manual_seed(817)
    nodes = [torch.randn(2, 3, generator=generator).double() for _ in range(4)]
    edges = {
        child: torch.randn(2, 2, 3, generator=generator).double()
        for child in parents
    }
    raw, _ = _cartesian(nodes, edges, parents)
    normalized_nodes, normalized_edges = _normalize(
        nodes,
        edges,
        root,
        parents,
        "joint",
    )
    actual, _ = _cartesian(normalized_nodes, normalized_edges, parents)
    expected = (raw - raw.max()) / (raw.max() - raw.min())
    assert torch.allclose(actual, expected, atol=1e-14, rtol=0)
    assert abs(float(actual.min()) + 1) < 1e-14
    assert abs(float(actual.max())) < 1e-14


def test_table_is_per_whole_factor_and_constant_is_zero() -> None:
    node = torch.tensor([[1.0, 10.0], [2.0, 20.0]], dtype=torch.float64)
    edge = torch.tensor(
        [[[1.0, 4.0], [2.0, 3.0]], [[6.0, 0.0], [5.0, 2.0]]],
        dtype=torch.float64,
    )
    nodes, edges = _normalize([node, node], {0: edge}, 1, {0: 1}, "table")
    assert torch.equal(nodes[0], (node - 20) / 19)
    assert torch.equal(edges[0], (edge - 6) / 6)
    nodes, edges = _normalize(
        [torch.ones(2, 3)],
        {},
        0,
        {},
        "joint",
    )
    assert not nodes[0].any()
    assert not edges


@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("temperature", (1.0, 0.6, 2.0))
def test_sampling_matches_enumerated_conditional(
    topology: str,
    temperature: float,
) -> None:
    fit, config = _problem(topology, "table", count=3)
    fit.solve(config)
    _, coordinates = _cartesian(fit.nodes, fit.edges, fit.parents)
    state = 1
    joint = _law(fit, coordinates)
    selected = [
        index for index, coord in enumerate(coordinates) if coord[-1] == state
    ]
    expected = (joint[selected].log() / temperature).softmax(0)
    token_coordinates = [coordinates[index][:-1] for index in selected]
    bins = {
        coordinate: index for index, coordinate in enumerate(token_coordinates)
    }
    counts = torch.zeros(len(bins), dtype=torch.float64)
    generator = torch.Generator().manual_seed(2941)
    samples = 2500
    for _ in range(samples):
        draw = tuple(fit.sample(state, temperature, generator))
        counts[bins[draw]] += 1
    # Seed 2941; conservative simultaneous Hoeffding bound at alpha=1e-4.
    bound = math.sqrt(math.log(2 * len(bins) / 1e-4) / (2 * samples))
    assert float((counts / samples - expected).abs().max()) < bound


def test_hw_rewards_fit_and_sampling_law() -> None:
    states = 4
    tokens = torch.tensor([1, 4, 9])
    raw = _token_table(tokens, states)
    for row, token in enumerate(tokens):
        for state in range(states):
            assert token_reward(int(token), state, states) == raw[row, state]
    nodes, edges = _normalize([raw], {}, 0, {}, "table")
    targets = [torch.tensor([0.2, 0.3, 0.5], dtype=torch.float64)]
    config = TransportConfig(
        states=states,
        epsilon=0.3,
        max_iter=1000,
        tolerance=1e-9,
    )
    fit = _TreeFit([nodes[0] / config.epsilon], edges, targets, 0, {})
    assert fit.solve(config)["residual"] <= config.tolerance
    reward, coordinates = _cartesian(fit.nodes, fit.edges, {})
    oracle = _dense_ipf(reward, coordinates, targets, states, 1)
    assert torch.allclose(_law(fit, coordinates), oracle, atol=1e-9, rtol=0)
    conditional = oracle.reshape(3, states)[:, 2]
    conditional /= conditional.sum()
    generator = torch.Generator().manual_seed(982)
    counts = torch.zeros(3)
    for _ in range(2500):
        counts[fit.sample(2, 1, generator)[0]] += 1
    # Seed 982; simultaneous Hoeffding confidence bound as above.
    bound = math.sqrt(math.log(6 / 1e-4) / 5000)
    assert float((counts / 2500 - conditional).abs().max()) < bound


def _signed(value: int) -> int:
    value &= (1 << 64) - 1
    return value if value < 1 << 63 else value - (1 << 64)


def _reference_mix(value: int) -> int:
    value = _signed(value + 0x9E3779B97F4A7C15)
    value = _signed((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9)
    value = _signed((value ^ (value >> 27)) * 0x94D049BB133111EB)
    return _signed(value ^ (value >> 31))


def test_pair_reward_signed_splitmix_and_factor_consistency() -> None:
    states = 7
    child, parent = 19, 2
    hashed = _reference_mix(child * 999983 + 0x47524D5041495231)
    hashed = _reference_mix(hashed ^ (parent * 1000003))
    uniforms = [
        (
            (
                _reference_mix(
                    hashed ^ _signed(state * 0x2545F4914F6CDD1D),
                )
                & ((1 << 53) - 1)
            )
            + 0.5
        )
        / 2**53
        for state in range(states)
    ]
    raw = torch.exp(
        torch.erfinv(
            2 * torch.tensor(uniforms, dtype=torch.float64) - 1,
        )
        * math.sqrt(2)
    )
    expected = (raw - raw.mean()) / (raw.std() + 1e-12)
    table = _pair_table(torch.tensor([child]), torch.tensor([parent]), states)
    assert torch.equal(table[0, 0], expected)
    for state in range(states):
        assert pair_reward(child, parent, state, states) == expected[state]
    expanded = _pair_table(
        torch.tensor([7, child]),
        torch.tensor([parent, 6]),
        states,
    )
    assert torch.equal(expanded[1, 0], table[0, 0])


def test_secret_rule_and_hw_reference() -> None:
    for address in (0, 1, 19):
        rng = np.random.default_rng(
            (15485863 * (address + 1) + 32452867 * 17) % (2**63 - 1),
        )
        assert side_state(address, 17, 9) == int(rng.integers(9))
    raw = np.random.default_rng(4 * 999983).lognormal(0, 1, 9)
    expected = (raw - raw.mean()) / (raw.std() + 1e-12)
    assert np.array_equal(
        [token_reward(4, state, 9) for state in range(9)],
        expected,
    )


def test_ragged_supports_and_singleton_pair_is_not_hw() -> None:
    probabilities = torch.tensor(
        [
            [0.6, 0.3, 0.1, 0.0],
            [0.0, 0.0, 1.0, 0.0],
        ],
        dtype=torch.float64,
    )
    config = TransportConfig(
        states=4,
        epsilon=0.4,
        top_p=0.7,
        cap=3,
        tolerance=1e-8,
    )
    result = couple(
        probabilities,
        [19, 22],
        block_index=4,
        key=7,
        seed=89,
        config=config,
    )
    assert result.diagnostics["support_sizes"] == [2, 1]
    assert result.diagnostics["support_masses"] == pytest.approx([0.9, 1])
    assert result.token_ids[0] in (0, 1)
    assert result.token_ids[1] == 2
    assert result.diagnostics["converged"]
    singleton = couple(
        probabilities[:1],
        [19],
        block_index=4,
        key=7,
        seed=89,
        config=config,
    )
    assert singleton.diagnostics["singleton_pair_only"]
    assert not singleton.diagnostics["intervention"]
    assert singleton.diagnostics["edges"] == 0
    assert singleton.diagnostics["residual"] <= config.tolerance


def test_public_singleton_sampling_has_no_hidden_hw() -> None:
    probabilities = torch.tensor([[0.2, 0.8]], dtype=torch.float64)
    counts = torch.zeros(2)
    config = TransportConfig(states=3, epsilon=0.01)
    for seed in range(1000):
        result = couple(
            probabilities,
            [7],
            block_index=1,
            key=17,
            seed=seed,
            config=config,
        )
        counts[result.token_ids[0]] += 1
    # Seeds 0..999; simultaneous Hoeffding bound, alpha=1e-4.
    bound = math.sqrt(math.log(4 / 1e-4) / 2000)
    assert float((counts / 1000 - probabilities[0]).abs().max()) < bound


@pytest.mark.parametrize("mode", ("position", "shared_block"))
def test_public_hw_and_addressed_states(mode: str) -> None:
    config = TransportConfig(states=4, epsilon=0.4, tolerance=1e-8)
    probabilities = torch.tensor([[0.25, 0.75], [0.5, 0.5]])
    result = couple(
        probabilities,
        [31, 81],
        block_index=7,
        key=9,
        seed=81,
        config=config,
        unary=True,
        secret_mode=mode,
    )
    addresses = [31, 81] if mode == "position" else [7, 7]
    assert result.diagnostics["states"] == [
        side_state(address, 9, 4) for address in addresses
    ]
    assert len(result.diagnostics["fits"]) == 2
    assert result.diagnostics["edges"] == 0
    assert result.diagnostics["converged"]
    reordered = couple(
        probabilities.flip(0),
        [81, 31],
        block_index=7,
        key=9,
        seed=81,
        config=config,
        unary=True,
        secret_mode=mode,
    )
    assert (
        reordered.diagnostics["states"] == result.diagnostics["states"][::-1]
    )


def test_nonconvergence_warns_and_temperature_telemetry() -> None:
    config = TransportConfig(
        states=3,
        max_iter=1,
        epsilon=0.1,
        tolerance=1e-12,
        output_temperature=0.5,
    )
    with pytest.warns(RuntimeWarning, match="retaining the last iterate"):
        result = couple(
            torch.tensor([[0.2, 0.8], [0.7, 0.3]], dtype=torch.float64),
            [0, 1],
            block_index=0,
            key=3,
            seed=16,
            config=config,
        )
    assert not result.diagnostics["converged"]
    assert math.isfinite(result.diagnostics["residual"])
    assert result.diagnostics["iterations"] == 1
    assert not result.diagnostics["marginal_preservation_at_temperature_one"]
    assert result.diagnostics["output_temperature"] == 0.5


@pytest.mark.parametrize(
    "changes",
    [
        {"states": 1},
        {"states": True},
        {"epsilon": 0},
        {"epsilon": float("inf")},
        {"tolerance": float("nan")},
        {"cap": -1},
        {"max_iter": 1.5},
        {"top_p": 1.1},
        {"normalization": "channel"},
        {"backend": "automatic"},
        {"output_temperature": 0},
    ],
)
def test_invalid_config(changes: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        TransportConfig(**changes)


def test_frozen_config() -> None:
    config = TransportConfig()
    with pytest.raises(FrozenInstanceError):
        config.cap = 5


@pytest.mark.parametrize(
    "probabilities,positions,extras",
    [
        (torch.tensor([[0.2, 0.8]]), [0, 1], {}),
        (torch.tensor([[0.2, 0.8], [0.5, 0.5]]), [0, 0], {}),
        (torch.tensor([[0.2, 0.8]]), [-1], {}),
        (torch.tensor([[0.2, 0.8]]), [0], {"secret_mode": "trajectory"}),
        (torch.tensor([[0.2, 0.8]]), [0], {"secret_mode": "position"}),
        (torch.tensor([[0.2, 0.8]]), [0], {"topology": "star"}),
        (torch.tensor([[float("nan"), 0.8]]), [0], {}),
        (torch.tensor([[-0.2, 1.2]]), [0], {}),
        (torch.tensor([[0.0, 0.0]]), [0], {}),
        (torch.tensor([[1, 0]]), [0], {}),
        (torch.empty(0, 3), [], {}),
        (torch.tensor([[0.2, 0.8]]), [0], {"key": True}),
    ],
)
def test_invalid_inputs(
    probabilities: torch.Tensor,
    positions: list[int],
    extras: dict[str, object],
) -> None:
    arguments = dict(block_index=0, key=7, seed=81, config=TransportConfig())
    arguments.update(extras)
    with pytest.raises(ValueError):
        couple(probabilities, positions, **arguments)


def test_score_input_validation_and_two_states() -> None:
    for arguments in ((1, 0, 1), (1, 2, 2), (-1, 0, 2), (1, True, 2)):
        with pytest.raises(ValueError):
            token_reward(*arguments)
    with pytest.raises(ValueError):
        side_state(-1, 7, 2)
    assert math.isfinite(pair_reward(0, 1, 0, 2))
    assert parent_map(4, "chain") == (3, {0: 1, 1: 2, 2: 3})
    assert parent_map(4, "balanced") == (1, {0: 1, 2: 1, 3: 2})
    assert parent_map(4, "middle_star") == (1, {0: 1, 2: 1, 3: 1})


def test_support_cap_and_seed_reproducibility() -> None:
    config = TransportConfig(states=3, epsilon=0.4, cap=2)
    probabilities = torch.tensor([[0.2, 0.1, 0.3, 0.4]])
    tokens, targets = _supports(probabilities, config)
    assert tokens[0].tolist() == [3, 2]
    assert targets[0].tolist() == pytest.approx([4 / 7, 3 / 7])
    first = couple(
        probabilities,
        [9],
        block_index=4,
        key=8,
        seed=11,
        config=config,
    )
    second = couple(
        probabilities,
        [9],
        block_index=4,
        key=8,
        seed=11,
        config=config,
    )
    assert first.token_ids == second.token_ids
    assert first.diagnostics == second.diagnostics
    with pytest.raises(ValueError, match="CUDA probabilities"):
        couple(
            probabilities,
            [9],
            block_index=4,
            key=8,
            seed=11,
            config=replace(config, backend="cuda_graph"),
        )


def test_retained_probabilities_stable_ties_and_uncapped() -> None:
    probabilities = torch.tensor(
        [[0.3, 0.3, 0.3, 0.1], [0.0, 0.5, 0.0, 0.5]],
        dtype=torch.float64,
    )
    retained = retained_probabilities(probabilities, top_p=0.6, cap=0)
    expected = torch.tensor(
        [[0.5, 0.5, 0.0, 0.0], [0.0, 0.5, 0.0, 0.5]],
        dtype=torch.float64,
    )
    assert torch.equal(retained, expected)
    uncapped = retained_probabilities(probabilities, cap=0)
    assert torch.allclose(uncapped, probabilities, atol=1e-15, rtol=0)
    config = TransportConfig(states=3, epsilon=0.4, top_p=0.6, cap=0)
    indices, targets = _supports(probabilities, config)
    for node, (tokens, target) in enumerate(
        zip(indices, targets, strict=True)
    ):
        assert torch.equal(retained[node, tokens], target)
    capped = retained_probabilities(probabilities, cap=1)
    assert capped.tolist() == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]


@CUDA
@pytest.mark.parametrize("topology", TOPOLOGIES)
@pytest.mark.parametrize("normalization", ("table", "joint"))
def test_cuda_graph_replay_matches_torch_and_cpu(
    topology: str,
    normalization: str,
) -> None:
    cpu, config = _problem(topology, normalization)
    eager, _ = _problem(topology, normalization, device="cuda")
    graphed, _ = _problem(topology, normalization, device="cuda")
    cpu.solve(config)
    eager.solve(config)
    diagnostics = graphed.solve(replace(config, backend="cuda_graph"))
    assert diagnostics["graph_replays"] == diagnostics["iterations"] > 0
    assert diagnostics["converged"]
    _, coordinates = _cartesian(cpu.nodes, cpu.edges, cpu.parents)
    cpu_law = _law(cpu, coordinates)
    assert torch.allclose(
        _law(eager, coordinates).cpu(),
        cpu_law,
        atol=1e-9,
        rtol=0,
    )
    assert torch.allclose(
        _law(graphed, coordinates).cpu(),
        cpu_law,
        atol=1e-9,
        rtol=0,
    )
    assert torch.allclose(
        _pair_table(torch.tensor([9]), torch.tensor([4]), 7),
        _pair_table(
            torch.tensor([9], device="cuda"),
            torch.tensor([4], device="cuda"),
            7,
        ).cpu(),
        atol=1e-12,
        rtol=0,
    )


@CUDA
def test_cuda_public_backend_and_hw_ragged_support() -> None:
    probabilities = torch.tensor(
        [[0.2, 0.8, 0.0], [0.0, 0.0, 1.0]],
        device="cuda",
    )
    for unary in (True, False):
        result = couple(
            probabilities,
            [9, 16],
            block_index=4,
            key=8,
            seed=11,
            config=TransportConfig(
                states=4,
                epsilon=0.4,
                backend="cuda_graph",
            ),
            unary=unary,
        )
        assert result.diagnostics["graph_replays"] > 0
        assert result.diagnostics["converged"]
        assert result.token_ids[1] == 2
