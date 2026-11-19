"""Shared-state tree transport using sequential log-domain IPF and exact BP.

The fitted law is proportional to exp(sum(node + token scaling) + sum(edge)
+ state scaling). All token and uniform state marginals are fitted.
Table scales each entire factor over candidates and states; Joint scales the
total reward using shared-state tree extrema, never separate state slices.
No Cartesian tensor is constructed by the implementation.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from .scores import (
    _integer,
    _pair_table,
    _token_table,
    parent_map,
    side_state,
)


@dataclass(frozen=True)
class TransportConfig:
    """Validated numerical and support controls; no global settings."""

    states: int = 256
    epsilon: float = 0.03
    max_iter: int = 300
    tolerance: float = 1e-5
    normalization: str = "table"
    backend: str = "torch"
    output_temperature: float = 1.0
    top_p: float = 1.0
    cap: int = 20

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        _integer(self.states, "states", 2)
        _integer(self.max_iter, "max_iter", 1)
        _integer(self.cap, "cap", 0)
        for name in ("epsilon", "tolerance", "output_temperature", "top_p"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(value)
                or value <= 0
            ):
                raise ValueError(f"{name} must be finite and positive")
        if self.top_p > 1:
            raise ValueError("top_p must be <= 1")
        if self.normalization not in ("joint", "table"):
            raise ValueError("normalization must be joint or table")
        if self.backend not in ("torch", "cuda_graph"):
            raise ValueError("backend must be torch or cuda_graph")


@dataclass
class CouplingResult:
    token_ids: list[int]
    diagnostics: dict[str, Any]


def _order(
    count: int,
    root: int,
    parents: dict[int, int],
) -> tuple[list[list[int]], list[int]]:
    children: list[list[int]] = [[] for _ in range(count)]
    for child, parent in parents.items():
        children[parent].append(child)
    order = [root]
    for node in order:
        order.extend(children[node])
    return children, order


def _normalize(
    nodes: list[torch.Tensor],
    edges: dict[int, torch.Tensor],
    root: int,
    parents: dict[int, int],
    mode: str,
) -> tuple[list[torch.Tensor], dict[int, torch.Tensor]]:
    if mode == "table":

        def scale(value: torch.Tensor) -> torch.Tensor:
            span = value.amax() - value.amin()
            return (value - value.amax()) / torch.where(
                span > 0,
                span,
                torch.ones_like(span),
            )

        return [scale(node) for node in nodes], {
            child: scale(edge) for child, edge in edges.items()
        }
    children, order = _order(len(nodes), root, parents)
    lower, upper = list(nodes), list(nodes)
    for node in reversed(order):
        for child in children[node]:
            lower[node] = lower[node] + (
                lower[child][:, None, :] + edges[child]
            ).amin(dim=0)
            upper[node] = upper[node] + (
                upper[child][:, None, :] + edges[child]
            ).amax(dim=0)
    minimum, maximum = lower[root].amin(), upper[root].amax()
    span = maximum - minimum
    divisor = torch.where(span > 0, span, torch.ones_like(span))
    active = (span > 0).double()
    scaled = [node / divisor * active for node in nodes]
    scaled[root] = scaled[root] - maximum / divisor * active
    return scaled, {
        child: edge / divisor * active for child, edge in edges.items()
    }


class _TreeFit:
    """Small reference BP engine with in-place scalings for graph replay."""

    def __init__(
        self,
        nodes: list[torch.Tensor],
        edges: dict[int, torch.Tensor],
        targets: list[torch.Tensor],
        root: int,
        parents: dict[int, int],
    ) -> None:
        self.nodes, self.edges, self.targets = nodes, edges, targets
        self.root, self.parents = root, parents
        self.children, self.order = _order(len(nodes), root, parents)
        self.log_targets = [target.log() for target in targets]
        self.scalings = [torch.zeros_like(target) for target in targets]
        self.state_scaling = torch.zeros_like(nodes[0][0])

    def messages(
        self,
        temperature: float = 1.0,
    ) -> tuple[list[torch.Tensor], dict[int, torch.Tensor]]:
        local = [
            (node + scaling[:, None]) / temperature
            for node, scaling in zip(self.nodes, self.scalings, strict=True)
        ]
        local[self.root] = (
            local[self.root] + self.state_scaling[None, :] / temperature
        )
        up: dict[int, torch.Tensor] = {}
        subtree = list(local)
        for node in reversed(self.order):
            for child in self.children[node]:
                subtree[node] = subtree[node] + up[child]
            if node != self.root:
                up[node] = torch.logsumexp(
                    subtree[node][:, None, :] + self.edges[node] / temperature,
                    dim=0,
                )
        return subtree, up

    def beliefs(self) -> list[torch.Tensor]:
        subtree, up = self.messages()
        context = [torch.zeros_like(node) for node in self.nodes]
        beliefs = list(subtree)
        log_z = torch.logsumexp(subtree[self.root].reshape(-1), dim=0)
        for parent in self.order:
            beliefs[parent] = subtree[parent] + context[parent] - log_z
            for child in self.children[parent]:
                outside = subtree[parent] + context[parent] - up[child]
                context[child] = torch.logsumexp(
                    outside[None, :, :] + self.edges[child],
                    dim=1,
                )
        return beliefs

    def sweep(self) -> None:
        for node, scaling in enumerate(self.scalings):
            marginal = torch.logsumexp(self.beliefs()[node], dim=1)
            updated = scaling + self.log_targets[node] - marginal
            scaling.copy_(updated - updated.amax())
        phase = torch.logsumexp(self.beliefs()[self.root], dim=0)
        updated = self.state_scaling - math.log(len(phase)) - phase
        self.state_scaling.copy_(updated - updated.amax())

    def residuals(self) -> tuple[float, float]:
        beliefs = self.beliefs()
        token_error = max(
            float((belief.logsumexp(1).exp() - target).abs().amax())
            for belief, target in zip(beliefs, self.targets, strict=True)
        )
        state_error = float(
            (
                beliefs[self.root].logsumexp(0).exp()
                - 1 / self.state_scaling.numel()
            )
            .abs()
            .amax()
        )
        return token_error, state_error

    def graph_step(self) -> tuple[Callable[[], None], torch.cuda.CUDAGraph]:
        device = self.nodes[0].device
        if device.type != "cuda" or not torch.cuda.is_available():
            raise ValueError("cuda_graph requires CUDA probabilities")
        with torch.cuda.device(device):
            stream = torch.cuda.Stream(device=device)
            if not isinstance(stream, torch.cuda.Stream):
                raise RuntimeError("CUDA did not allocate a usable stream")
            stream.wait_stream(torch.cuda.current_stream(device))
            with torch.cuda.stream(stream):
                self.sweep()
                self.sweep()
            torch.cuda.current_stream(device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                self.sweep()
            for scaling in [*self.scalings, self.state_scaling]:
                scaling.zero_()
        return graph.replay, graph

    def solve(self, config: TransportConfig) -> dict[str, Any]:
        step = self.sweep
        graph = None
        if config.backend == "cuda_graph":
            step, graph = self.graph_step()
        converged = False
        for _iteration in range(1, config.max_iter + 1):
            step()
            token_error, state_error = self.residuals()
            residual = max(token_error, state_error)
            if not math.isfinite(residual):
                raise FloatingPointError("IPF produced nonfinite marginals")
            if residual <= config.tolerance:
                converged = True
                break
        if not converged:
            warnings.warn(
                f"IPF did not converge after {_iteration} sweeps "
                f"(residual={residual:.3g}); retaining the last iterate",
                RuntimeWarning,
                stacklevel=3,
            )
        return {
            "iterations": _iteration,
            "converged": converged,
            "residual": residual,
            "token_residual": token_error,
            "state_residual": state_error,
            "graph_replays": _iteration if graph is not None else 0,
        }

    def sample(
        self,
        state: int,
        temperature: float,
        generator: torch.Generator,
    ) -> list[int]:
        # Recompute messages after tempering every factor of the whole joint.
        subtree, _ = self.messages(temperature)
        choices = [0] * len(self.nodes)
        for node in self.order:
            logits = subtree[node][:, state]
            if node != self.root:
                logits = logits + (
                    self.edges[node][:, choices[self.parents[node]], state]
                    / temperature
                )
            choices[node] = int(
                torch.multinomial(
                    logits.softmax(0),
                    1,
                    generator=generator,
                ).item()
            )
        return choices


def _supports(
    probabilities: torch.Tensor,
    config: TransportConfig,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    indices, targets = [], []
    for row in probabilities.detach().double():
        tokens = torch.argsort(row, descending=True, stable=True)
        values = row[tokens]
        # Include the token crossing the nucleus threshold, exclude zeros.
        previous = torch.cat((values.new_zeros(1), values.cumsum(0)[:-1]))
        keep = values > 0
        if config.top_p < 1:
            keep = keep & (previous < config.top_p)
        tokens, values = tokens[keep], values[keep]
        if config.cap:
            tokens, values = tokens[: config.cap], values[: config.cap]
        indices.append(tokens)
        targets.append(values / values.sum())
    return indices, targets


def _validate_probabilities(probabilities: torch.Tensor) -> None:
    if (
        not isinstance(probabilities, torch.Tensor)
        or probabilities.layout != torch.strided
        or not probabilities.is_floating_point()
        or probabilities.ndim != 2
        or min(probabilities.shape) < 1
    ):
        raise ValueError("probabilities must be a nonempty floating [N,V]")
    if (
        not torch.isfinite(probabilities).all()
        or (probabilities < 0).any()
        or not torch.allclose(
            probabilities.double().sum(1),
            torch.ones(
                probabilities.shape[0],
                dtype=torch.float64,
                device=probabilities.device,
            ),
            atol=1e-6,
            rtol=1e-6,
        )
    ):
        raise ValueError("probabilities must contain normalized finite rows")


def retained_probabilities(
    probabilities: torch.Tensor,
    *,
    top_p: float = 1.0,
    cap: int = 20,
) -> torch.Tensor:
    """Return [N,V] float64 supported marginals on the input device.

    Positive tokens are stably sorted by descending probability, retaining the
    nucleus-crossing token and then applying the cap (0 means uncapped). Zeros
    fill excluded entries. This is exactly the support rule used by ``couple``.
    """
    config = TransportConfig(top_p=top_p, cap=cap)
    _validate_probabilities(probabilities)
    indices, targets = _supports(probabilities, config)
    result = torch.zeros_like(probabilities, dtype=torch.float64)
    for node, (tokens, target) in enumerate(
        zip(indices, targets, strict=True)
    ):
        result[node, tokens] = target
    return result


def _validate_inputs(
    probabilities: torch.Tensor,
    positions: Sequence[int],
    block_index: int,
    key: int,
    seed: int,
    config: TransportConfig,
    topology: str,
    unary: bool,
    secret_mode: str,
) -> None:
    if not isinstance(config, TransportConfig):
        raise ValueError("config must be a TransportConfig")
    config.validate()
    _validate_probabilities(probabilities)
    if len(positions) != probabilities.shape[0]:
        raise ValueError("positions must match probability rows")
    addresses = [_integer(position, "position", 0) for position in positions]
    if len(set(addresses)) != len(addresses):
        raise ValueError("positions must be distinct")
    _integer(block_index, "block_index", 0)
    _integer(key, "key")
    _integer(seed, "seed")
    if topology == "dilated":
        raise ValueError(
            "dilation generation is unavailable: exact multi-state "
            "full-budget fitting is not implemented"
        )
    parent_map(len(positions), topology)
    if type(unary) is not bool:
        raise ValueError("unary must be a boolean")
    if secret_mode not in ("shared_block", "position"):
        raise ValueError("unsupported secret mode")
    if not unary and secret_mode != "shared_block":
        raise ValueError("pair-only transport requires shared_block secrets")
    if config.backend == "cuda_graph" and probabilities.device.type != "cuda":
        raise ValueError("cuda_graph requires CUDA probabilities")


@torch.no_grad()
def couple(
    probabilities: torch.Tensor,
    positions: Sequence[int],
    *,
    block_index: int,
    key: int,
    seed: int,
    config: TransportConfig,
    topology: str = "chain",
    unary: bool = False,
    secret_mode: str = "shared_block",
) -> CouplingResult:
    """Sample a fitted fixed-secret law on truncated, renormalized supports.

    ``unary=True`` fits independent HW token/state transports, not a joint
    unary-plus-pair model. HW scores are the exact PCG64 rewards used here.
    Pair-only uses the coordinate-independent unkeyed token-pair-v1 rewards.
    The key selects the shared secret; the seed controls only token sampling.
    Marginal preservation refers to the fitted supported law at temperature 1,
    averaged over a uniform secret, not to a particular fixed secret.
    """
    _validate_inputs(
        probabilities,
        positions,
        block_index,
        key,
        seed,
        config,
        topology,
        unary,
        secret_mode,
    )
    indices, targets = _supports(probabilities, config)
    generator = torch.Generator(device=probabilities.device)
    generator.manual_seed(int(seed) % 2**63)
    shared = side_state(block_index, key, config.states)
    states = [
        side_state(position, key, config.states)
        if secret_mode == "position"
        else shared
        for position in positions
    ]
    fits: list[dict[str, Any]] = []
    if unary:
        choices = []
        for tokens, target, state in zip(
            indices, targets, states, strict=True
        ):
            nodes, edges = _normalize(
                [_token_table(tokens, config.states)],
                {},
                0,
                {},
                config.normalization,
            )
            fit = _TreeFit(
                [nodes[0] / config.epsilon],
                edges,
                [target],
                0,
                {},
            )
            fits.append(fit.solve(config))
            choices.append(
                fit.sample(
                    state,
                    config.output_temperature,
                    generator,
                )[0]
            )
    else:
        root, parents = parent_map(len(indices), topology)
        nodes = [
            target.new_zeros((len(target), config.states))
            for target in targets
        ]
        edges = {
            child: _pair_table(indices[child], indices[parent], config.states)
            for child, parent in parents.items()
        }
        nodes, edges = _normalize(
            nodes,
            edges,
            root,
            parents,
            config.normalization,
        )
        fit = _TreeFit(
            [node / config.epsilon for node in nodes],
            {child: edge / config.epsilon for child, edge in edges.items()},
            targets,
            root,
            parents,
        )
        fits.append(fit.solve(config))
        choices = fit.sample(shared, config.output_temperature, generator)
    diagnostics: dict[str, Any] = {
        "backend": config.backend,
        "normalization": config.normalization,
        "topology": topology,
        "secret_mode": secret_mode,
        "states": states,
        "support_sizes": [len(token) for token in indices],
        "support_token_ids": [token.cpu().tolist() for token in indices],
        "support_masses": [
            float(probabilities[node, tokens].sum())
            for node, tokens in enumerate(indices)
        ],
        "fits": fits,
        "iterations": max(item["iterations"] for item in fits),
        "residual": max(item["residual"] for item in fits),
        "converged": all(item["converged"] for item in fits),
        "graph_replays": sum(item["graph_replays"] for item in fits),
        "edges": 0 if unary else len(indices) - 1,
        "intervention": unary or len(indices) > 1,
        "singleton_pair_only": not unary and len(indices) == 1,
        "reward_version": "hw-pcg64-v1" if unary else "token-pair-v1",
        "output_temperature": config.output_temperature,
        "marginal_preservation_at_temperature_one": config.output_temperature
        == 1
        and all(item["converged"] for item in fits),
        "marginal_scope": "renormalized_support_averaged_over_uniform_secret",
        "temperature_scope": "whole_conditional_joint_with_refreshed_messages",
    }
    return CouplingResult(
        [
            int(tokens[choice])
            for tokens, choice in zip(indices, choices, strict=True)
        ],
        diagnostics,
    )
