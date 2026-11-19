"""Exact dilated BP/IPF adapted from the 2026-11-15 research forest_bp.py."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import replace
from typing import Any

import torch

from .scores import DilatedEdge, _integer, _pair_table, dilated_state
from .transport import (
    CouplingResult,
    TransportConfig,
    _supports,
    _validate_probabilities,
)

_Term = tuple[DilatedEdge, torch.Tensor]


class DilatedLaw:
    """Table-normalized chains with joint uniform secret-tuple constraints."""

    @torch.no_grad()
    def __init__(
        self,
        selected: Mapping[int, torch.Tensor],
        latent: Mapping[int, torch.Tensor],
        fixed: Mapping[int, int],
        edges: Sequence[DilatedEdge],
        *,
        config: TransportConfig,
        state_chunk: int = 64,
        neighbour_chunk: int = 16,
        max_bytes: int = 2 * 1024**3,
    ) -> None:
        if not isinstance(config, TransportConfig):
            raise ValueError("config must be a TransportConfig")
        config.validate()
        if config.normalization != "table":
            raise ValueError(
                "dilated transport supports only Table normalization"
            )
        if config.backend != "torch":
            raise ValueError("dilated transport: cuda_graph is unsupported")
        self.config = config
        self.state_chunk = _integer(state_chunk, "state_chunk", 1)
        self.neighbour_chunk = _integer(neighbour_chunk, "neighbour_chunk", 1)
        self.max_bytes = _integer(max_bytes, "max_bytes", 1)
        if (
            not selected
            or set(selected) & (set(latent) | set(fixed))
            or set(latent) & set(fixed)
        ):
            raise ValueError("selected, latent and fixed must be disjoint")
        for pos in selected:
            _integer(pos, "selected position", 0)
        for pos in (*latent, *fixed):
            _integer(pos, "neighbour position")
        if any(not isinstance(edge, DilatedEdge) for edge in edges):
            raise ValueError("edges must contain DilatedEdge objects")
        if len(set(edges)) != len(edges):
            raise ValueError("duplicate public edge")
        strides = {edge.right - edge.left for edge in edges}
        if len(strides) > 1 or any(stride < 1 for stride in strides):
            raise ValueError("public edges must have one positive stride")
        stride = next(iter(strides), 5)
        for edge in edges:
            _integer(edge.left, "edge left")
            _integer(edge.right, "edge right", 0)
            _integer(edge.block, "edge block", 0)
            _integer(edge.residue, "edge residue", 0)
            if edge.residue != edge.right % stride:
                raise ValueError("edge residue must match right % stride")
            if edge.left not in selected and edge.right not in selected:
                raise ValueError(
                    "only selected-incident edges belong in a span"
                )
        if len({edge.right for edge in edges}) != len(edges):
            raise ValueError("public right endpoints must have unique owners")
        self.edges = tuple(sorted(edges, key=lambda edge: edge.right))
        required = {p for e in self.edges for p in (e.left, e.right)}
        if required - (set(selected) | set(latent) | set(fixed)):
            raise ValueError(
                "missing public neighbour observation or probability"
            )
        if (set(latent) | set(fixed)) - required:
            raise ValueError("only incident neighbours belong in the span")
        self.positions = tuple(sorted(selected))
        first = next(iter(selected.values()))
        if not isinstance(first, torch.Tensor):
            raise ValueError("probabilities must be tensors")
        self.device = first.device
        self.supports: dict[int, torch.Tensor] = {}
        targets: dict[int, torch.Tensor] = {}
        base: dict[int, torch.Tensor] = {}
        for pos, row in {**selected, **latent}.items():
            if (
                not isinstance(row, torch.Tensor)
                or row.device != self.device
                or row.ndim != 1
            ):
                raise ValueError("probabilities must be rows on one device")
            _validate_probabilities(row[None, :])
            row = row.detach().double()
            if pos in selected:
                supports, retained = _supports(row[None, :], config)
                ids, target = supports[0], retained[0]
                targets[pos] = target
                base[pos] = torch.zeros_like(target)
            else:
                ids = torch.nonzero(row > 0).flatten()
                base[pos] = row[ids].log()
            self.supports[pos] = ids
        for pos, token in fixed.items():
            token = _integer(token, "fixed token ID", 0)
            self.supports[pos] = torch.tensor([token], device=self.device)
            base[pos] = torch.zeros(1, dtype=torch.float64, device=self.device)
        self.residues = tuple(sorted({p % stride for p in selected}))
        self.chains = [
            sorted(p for p in selected if p % stride == residue)
            for residue in self.residues
        ]
        self.addresses = [
            sorted(
                {
                    (e.block, e.residue)
                    for e in self.edges
                    if e.residue == residue
                }
            )
            for residue in self.residues
        ]
        self.counts = [
            config.states ** len(addresses) for addresses in self.addresses
        ]
        c = len(self.chains)
        length = max(map(len, self.chains))
        k = max(len(self.supports[p]) for p in selected)
        m = max(self.counts)
        # Same conservative workspace guard as the research implementation.
        estimate = 8 * (
            2 * c * max(length - 1, 0) * k * k * config.states
            + 4 * c * self.state_chunk * ((length + 2) * k * k + length * k)
            + 4 * c * m
            + 6 * c * length * k
            + 2 * c * length * k * config.states
            + 4 * k * k * self.neighbour_chunk * config.states
        )
        if estimate > self.max_bytes:
            raise MemoryError(
                f"exact forest workspace estimate {estimate} bytes exceeds "
                f"max_bytes={self.max_bytes}; no supports or secret axes "
                "were truncated"
            )
        self.estimated_bytes = estimate
        self.base = torch.full(
            (c, length, k),
            -torch.inf,
            dtype=torch.float64,
            device=self.device,
        )
        self.targets = torch.zeros_like(self.base)
        self.active = torch.zeros(
            (c, length), dtype=torch.bool, device=self.device
        )
        self.lookup: dict[int, tuple[int, int]] = {}
        for batch, chain in enumerate(self.chains):
            for node in range(length):
                if node >= len(chain):
                    self.base[batch, node, 0] = 0
                    continue
                pos = chain[node]
                self.lookup[pos] = (batch, node)
                size = len(self.supports[pos])
                self.base[batch, node, :size] = base[pos]
                self.active[batch, node] = True
                self.targets[batch, node, :size] = targets[pos]
        self.scalings = torch.zeros_like(self.base)
        self.pairs = torch.zeros(
            (c, max(length - 1, 0), k, k, config.states),
            dtype=torch.float64,
            device=self.device,
        )
        self.divisors = torch.ones(
            (c, max(length - 1, 0)), dtype=torch.long, device=self.device
        )
        self.unaries = torch.zeros(
            (2, c, length, k, config.states),
            dtype=torch.float64,
            device=self.device,
        )
        self.unary_divisors = torch.ones(
            (2, c, length), dtype=torch.long, device=self.device
        )
        pair_terms, unary_terms = self._eliminate_neighbours(selected, latent)
        self.components = len(selected) - len(pair_terms)
        for batch, chain in enumerate(self.chains):
            for node, (left, right) in enumerate(
                zip(chain, chain[1:], strict=False)
            ):
                term = pair_terms.get((left, right))
                if term is None:
                    continue  # Unit factor, not a public reward/reconnection.
                edge, reward = term
                a, b = self.supports[right], self.supports[left]
                self.pairs[batch, node, : len(b), : len(a)] = reward
                axis = self.addresses[batch].index((edge.block, edge.residue))
                self.divisors[batch, node] = config.states ** (
                    len(self.addresses[batch]) - axis - 1
                )
            for node, pos in enumerate(chain):
                for slot, (edge, reward) in enumerate(
                    unary_terms.get(pos, [])
                ):
                    size = len(self.supports[pos])
                    self.unaries[slot, batch, node, :size] = reward
                    axis = self.addresses[batch].index(
                        (edge.block, edge.residue)
                    )
                    self.unary_divisors[slot, batch, node] = config.states ** (
                        len(self.addresses[batch]) - axis - 1
                    )
        self.log_state = torch.full(
            (c, m), -torch.inf, dtype=torch.float64, device=self.device
        )
        for batch, count in enumerate(self.counts):
            self.log_state[batch, :count] = -math.log(count)
        self.residual = math.inf
        self.state_residual = math.inf
        self.iterations = 0

    def _raw(
        self, edge: DilatedEdge, ids: Mapping[int, torch.Tensor]
    ) -> torch.Tensor:
        return _pair_table(ids[edge.right], ids[edge.left], self.config.states)

    def _bounds(
        self, edge: DilatedEdge, neighbour: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lower = self.base.new_tensor(torch.inf)
        upper = self.base.new_tensor(-torch.inf)
        ids = self.supports
        chunks: Sequence[int | None] = (
            [None]
            if neighbour is None
            else range(0, len(ids[neighbour]), self.neighbour_chunk)
        )
        for lo in chunks:
            part = ids
            if lo is not None and neighbour is not None:
                part = {
                    **ids,
                    neighbour: ids[neighbour][lo : lo + self.neighbour_chunk],
                }
            raw = self._raw(edge, part)
            lower = torch.minimum(lower, raw.amin())
            upper = torch.maximum(upper, raw.amax())
        span = upper - lower
        return upper, torch.where(span > 0, span, torch.ones_like(span))

    def _eliminate_neighbours(
        self,
        selected: Mapping[int, torch.Tensor],
        latent: Mapping[int, torch.Tensor],
    ) -> tuple[dict[tuple[int, int], _Term], dict[int, list[_Term]]]:
        """Integrate full masked rows before IPF without token grids."""
        pairs: dict[tuple[int, int], _Term] = {}
        unaries: dict[int, list[_Term]] = {}
        adjacency: dict[int, list[DilatedEdge]] = {}
        for edge in self.edges:
            if edge.left in selected and edge.right in selected:
                upper, span = self._bounds(edge)
                pairs[edge.left, edge.right] = (
                    edge,
                    (
                        (self._raw(edge, self.supports) - upper)
                        / (span * self.config.epsilon)
                    ).permute(1, 0, 2),
                )
            else:
                pos = edge.right if edge.left in selected else edge.left
                if pos not in latent:
                    upper, span = self._bounds(edge)
                    raw = (self._raw(edge, self.supports) - upper) / (
                        span * self.config.epsilon
                    )
                    neighbour = edge.left if pos == edge.right else edge.right
                    reward = raw[0] if pos == edge.right else raw[:, 0]
                    unaries.setdefault(neighbour, []).append((edge, reward))
                    continue
                adjacency.setdefault(pos, []).append(edge)
        for pos, incident in adjacency.items():
            bounds = [self._bounds(edge, pos) for edge in incident]
            neighbours = sorted(
                {
                    p
                    for edge in incident
                    for p in (edge.left, edge.right)
                    if p != pos
                }
            )
            shape = [len(self.supports[p]) for p in neighbours] + [
                self.config.states
            ]
            total = torch.full(
                shape, -torch.inf, dtype=torch.float64, device=self.device
            )
            ids = self.supports[pos]
            probabilities = (
                latent[pos].detach()[ids].double()
                if pos in latent
                else torch.ones(1, dtype=torch.float64, device=self.device)
            )
            if (
                len(incident) == 2
                and len({(e.block, e.residue) for e in incident}) != 1
            ):
                raise ValueError(
                    "integrated bridge must have one public secret address"
                )
            for lo in range(0, len(ids), self.neighbour_chunk):
                hi = lo + self.neighbour_chunk
                part = {**self.supports, pos: ids[lo:hi]}
                terms = []
                for edge, (upper, span) in zip(incident, bounds, strict=True):
                    raw = (self._raw(edge, part) - upper) / (
                        span * self.config.epsilon
                    )
                    terms.append(
                        raw if edge.left == pos else raw.permute(1, 0, 2)
                    )
                if len(terms) == 1:
                    value = torch.logsumexp(
                        terms[0] + probabilities[lo:hi].log()[None, :, None],
                        dim=1,
                    )
                else:
                    value = torch.logsumexp(
                        terms[0][:, None]
                        + terms[1][None, :]
                        + probabilities[lo:hi].log()[None, None, :, None],
                        dim=2,
                    )
                total = torch.logaddexp(total, value)
            if len(incident) == 1:
                unaries.setdefault(neighbours[0], []).append(
                    (incident[0], total)
                )
            else:
                pairs[neighbours[0], neighbours[1]] = (incident[0], total)
        return pairs, unaries

    def _factors(
        self, indices: torch.Tensor, temperature: float = 1.0
    ) -> list[torch.Tensor]:
        factors = []
        batch = torch.arange(len(self.chains), device=self.device)[:, None]
        for node in range(self.pairs.shape[1]):
            phases = (
                indices // self.divisors[:, node, None]
            ) % self.config.states
            table = self.pairs[:, node].permute(0, 3, 1, 2)
            factors.append(table[batch, phases] / temperature)
        return factors

    def _messages(
        self,
        indices: torch.Tensor,
        local: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], torch.Tensor]:
        local = self.base + self.scalings if local is None else local
        local = local / temperature
        factors = self._factors(indices, temperature)
        q = indices.shape[1]
        locals_ = []
        batch = torch.arange(len(self.chains), device=self.device)[:, None]
        for node in range(local.shape[1]):
            value = local[:, node, None, :].expand(-1, q, -1)
            for slot in range(2):
                phases = (
                    indices // self.unary_divisors[slot, :, node, None]
                ) % self.config.states
                table = self.unaries[slot, :, node].permute(0, 2, 1)
                value = value + table[batch, phases] / temperature
            locals_.append(value)
        forward = [locals_[0]]
        for node, factor in enumerate(factors):
            forward.append(
                locals_[node + 1]
                + torch.logsumexp(forward[-1][..., :, None] + factor, dim=-2)
            )
        backward = [torch.zeros_like(forward[-1])]
        for node in reversed(range(len(factors))):
            backward.append(
                torch.logsumexp(
                    factors[node]
                    + locals_[node + 1][..., None, :]
                    + backward[-1][..., None, :],
                    dim=-1,
                )
            )
        backward.reverse()
        return forward, backward, torch.logsumexp(forward[-1], dim=-1)

    def _chunks(
        self,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        for lo in range(0, self.log_state.shape[1], self.state_chunk):
            hi = min(lo + self.state_chunk, self.log_state.shape[1])
            indices = torch.arange(lo, hi, device=self.device).expand(
                len(self.chains), -1
            )
            yield lo, hi, indices

    def _uniform_states(self) -> None:
        error = self.base.new_zeros(())
        for lo, hi, indices in self._chunks():
            _, _, log_z = self._messages(indices)
            for batch, count in enumerate(self.counts):
                end = min(hi, count)
                if lo < end:
                    z = log_z[batch, : end - lo]
                    self.log_state[batch, lo:end] = -math.log(count) - z
                    error = torch.maximum(
                        error,
                        ((self.log_state[batch, lo:end] + z).exp() - 1 / count)
                        .abs()
                        .amax(),
                    )
        self.state_residual = float(error)

    @torch.no_grad()
    def marginals(self) -> torch.Tensor:
        """Selected marginals averaged over the full joint secret law."""
        result = torch.full_like(self.base, -torch.inf)
        for lo, hi, indices in self._chunks():
            forward, backward, _ = self._messages(indices)
            for node, (left, right) in enumerate(
                zip(forward, backward, strict=True)
            ):
                contribution = torch.logsumexp(
                    left + right + self.log_state[:, lo:hi, None], dim=1
                )
                result[:, node] = torch.logaddexp(
                    result[:, node], contribution
                )
        return result.exp()

    @torch.no_grad()
    def fit(self) -> DilatedLaw:
        self._uniform_states()
        for iteration in range(1, self.config.max_iter + 1):
            for node in range(self.base.shape[1]):
                active = self.active[:, node, None] & (
                    self.targets[:, node] > 0
                )
                if not bool(active.any()):
                    continue
                current = self.marginals()[:, node]
                adjustment = torch.zeros_like(current)
                adjustment[active] = (
                    self.targets[:, node][active].log() - current[active].log()
                )
                self.scalings[:, node] += adjustment
            self._uniform_states()
            values = self.marginals()
            error = torch.where(
                self.active[..., None], (values - self.targets).abs(), 0
            ).amax()
            self.residual, self.iterations = float(error), iteration
            if not math.isfinite(self.residual):
                raise FloatingPointError(
                    "forest BP/IPF produced a non-finite residual"
                )
            if max(self.residual, self.state_residual) <= (
                self.config.tolerance
            ):
                return self
        warnings.warn(
            f"IPF did not converge after {self.iterations} sweeps "
            f"(residual={self.residual:.3g}); retaining the last iterate",
            RuntimeWarning,
            stacklevel=2,
        )
        return self

    def _key_indices(self, key: int) -> torch.Tensor:
        key = _integer(key, "key")
        indices = []
        for addresses in self.addresses:
            index = 0
            for block, residue in addresses:
                index = index * self.config.states + dilated_state(
                    block, residue, key, self.config.states
                )
            indices.append(index)
        return torch.tensor(indices, device=self.device)[:, None]

    @torch.no_grad()
    def log_prob(self, tokens: Mapping[int, int], key: int) -> torch.Tensor:
        """Log probability under the whole tempered keyed conditional law."""
        if not self.iterations:
            raise RuntimeError(
                "fit must run before querying a conditional law"
            )
        if set(tokens) != set(self.positions):
            raise ValueError(
                "log_prob requires exactly the selected positions"
            )
        indices = self._key_indices(key)
        local = (self.base + self.scalings).clone()
        for pos, token in tokens.items():
            token = _integer(token, "selected token ID", 0)
            matches = torch.nonzero(self.supports[pos] == token).flatten()
            if not len(matches):
                return self.base.new_tensor(-torch.inf)
            batch, node = self.lookup[pos]
            keep = local[batch, node, matches[0]].clone()
            local[batch, node] = -torch.inf
            local[batch, node, matches[0]] = keep
        temperature = self.config.output_temperature
        _, _, constrained = self._messages(indices, local, temperature)
        _, _, normalizer = self._messages(indices, temperature=temperature)
        return (constrained - normalizer).sum()

    @torch.no_grad()
    def sample(self, key: int, generator: torch.Generator) -> dict[int, int]:
        if not self.iterations:
            raise RuntimeError("fit must run before sampling")
        indices = self._key_indices(key)
        temperature = self.config.output_temperature
        forward, _, _ = self._messages(indices, temperature=temperature)
        factors = self._factors(indices, temperature)
        choices = [
            torch.multinomial(
                forward[-1][:, 0].softmax(-1), 1, generator=generator
            ).squeeze(-1)
        ]
        batch = torch.arange(len(self.chains), device=self.device)
        for node in reversed(range(len(factors))):
            logits = (
                forward[node][:, 0] + factors[node][batch, 0, :, choices[-1]]
            )
            choices.append(
                torch.multinomial(
                    logits.softmax(-1), 1, generator=generator
                ).squeeze(-1)
            )
        choices.reverse()
        return {
            pos: int(self.supports[pos][choices[node][batch]])
            for pos, (batch, node) in self.lookup.items()
        }

    def diagnostics(self) -> dict[str, Any]:
        residual = max(self.residual, self.state_residual)
        converged = residual <= self.config.tolerance
        return {
            "algorithm": "dilated-forest-batched-bp-ipf-v1",
            "backend": self.config.backend,
            "normalization": self.config.normalization,
            "topology": "dilated",
            "positions": list(self.positions),
            "parallel_chains": len(self.chains),
            "components": self.components,
            "state_tuples_per_chain": self.counts,
            "secret_addresses": self.addresses,
            "secret_axis_count": sum(map(len, self.addresses)),
            "state_chunk": self.state_chunk,
            "neighbour_chunk": self.neighbour_chunk,
            "estimated_workspace_bytes": self.estimated_bytes,
            "iterations": self.iterations,
            "residual": residual,
            "token_residual": self.residual,
            "state_residual": self.state_residual,
            "converged": converged,
            "convergence_policy": "diagnostic_sample_final_finite_iterate",
            "graph_replays": 0,
            "edges": len(self.edges),
            "public_edges": [
                (e.left, e.right, e.block, e.residue) for e in self.edges
            ],
            "support_sizes": [
                len(self.supports[pos]) for pos in self.positions
            ],
            "support_token_ids": [
                self.supports[pos].cpu().tolist() for pos in self.positions
            ],
            "output_temperature": self.config.output_temperature,
            "temperature_scope": (
                "whole_conditional_joint_with_refreshed_messages"
            ),
            "marginal_preservation_at_temperature_one": (
                self.config.output_temperature == 1 and converged
            ),
            "marginal_scope": (
                "renormalized_support_averaged_over_uniform_joint_secret"
            ),
            "reward_version": "token-pair-v1",
        }


@torch.no_grad()
def fit_dilated(
    selected: Mapping[int, torch.Tensor],
    latent: Mapping[int, torch.Tensor],
    fixed: Mapping[int, int],
    edges: Sequence[DilatedEdge],
    *,
    config: TransportConfig,
    key: int,
    seed: int,
) -> CouplingResult:
    """Fit explicit public edges and sample tokens in sorted selected order."""
    from .dilated_optimized import BoundaryForestLaw

    if not isinstance(config, TransportConfig):
        raise ValueError("config must be a TransportConfig")
    config.validate()
    key = _integer(key, "key")
    seed = _integer(seed, "seed")
    if not selected:
        raise ValueError("selected positions must be nonempty")
    device = next(iter(selected.values())).device
    law = BoundaryForestLaw(
        selected,
        latent,
        fixed,
        edges,
        config=replace(config, backend="torch"),
        use_cuda_graph=config.backend == "cuda_graph",
        state_chunk=512 if device.type == "cuda" else 64,
        neighbour_chunk=256 if device.type == "cuda" else 16,
    ).fit()
    generator = torch.Generator(device=law.device)
    generator.manual_seed(seed % 2**63)
    assignments = law.sample(key, generator)
    return CouplingResult(
        [assignments[pos] for pos in law.positions], law.diagnostics()
    )
