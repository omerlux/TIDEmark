"""Sequential IPF with exact terminal-state elimination and cached BP."""

from __future__ import annotations

import math
import warnings
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch

from .dilated_transport import DilatedLaw
from .scores import DilatedEdge
from .transport import TransportConfig


class BoundaryForestLaw(DilatedLaw):
    """Keep the joint secret projection while contracting BP to S lanes."""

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
        use_cuda_graph: bool = False,
    ) -> None:
        if type(use_cuda_graph) is not bool:
            raise ValueError("use_cuda_graph must be boolean")
        super().__init__(
            selected,
            latent,
            fixed,
            edges,
            config=config,
            state_chunk=state_chunk,
            neighbour_chunk=neighbour_chunk,
            max_bytes=max_bytes,
        )
        if use_cuda_graph and self.device.type != "cuda":
            raise ValueError(
                "cuda_graph requires CUDA tensors; no CPU fallback"
            )
        self.use_cuda_graph = use_cuda_graph
        c, length, k = self.base.shape
        s = self.config.states
        if any(len(addresses) > 2 for addresses in self.addresses):
            raise ValueError(
                "boundary contraction requires at most two secret "
                "addresses per residue"
            )
        extra = 8 * c * (s * k * (2 * length + 3) + 3 * s * s * k)
        if self.estimated_bytes + extra > self.max_bytes:
            raise MemoryError(
                "boundary-contracted workspace estimate "
                f"{self.estimated_bytes + extra} exceeds "
                f"max_bytes={self.max_bytes}; no supports or secret axes "
                "were truncated"
            )
        self.estimated_bytes += extra
        self._suffix = self.base.new_empty((length, c, s, k))
        self._prefix = self.base.new_empty((c, s, k))
        self._belief = self.base.new_empty((c, s, k))
        self._batch = torch.arange(c, device=self.device)[:, None]
        self._indices = torch.arange(s, device=self.device).expand(c, -1)
        self._target_indices = [
            torch.nonzero(
                (self.active[:, i, None] & (self.targets[:, i] > 0)).flatten()
            ).flatten()
            for i in range(length)
        ]
        self._target_logs = [
            self.targets[:, i].flatten().index_select(0, indices).log()
            for i, indices in enumerate(self._target_indices)
        ]
        self._local_cache = (
            self.base.permute(1, 0, 2)[:, :, None]
            .expand(length, c, s, k)
            .clone()
        )
        self._future = self.base.new_zeros((c, k, s))
        self._boundary_nodes = [len(chain) - 1 for chain in self.chains]
        self._effective_boundary = self.base.new_zeros((c, s, k))
        for batch, chain in enumerate(self.chains):
            axes = len(self.addresses[batch])
            for node in range(len(chain)):
                for slot in range(2):
                    table = self.unaries[slot, batch, node]
                    divisor = int(self.unary_divisors[slot, batch, node])
                    if axes == 2 and divisor == 1 and bool((table != 0).any()):
                        if node != len(chain) - 1:
                            raise ValueError(
                                "future-state factor is not a terminal unary"
                            )
                        self._future[batch] += table
                    else:
                        self._local_cache[node, batch] += table.transpose(0, 1)
                if node + 1 < len(chain):
                    divisor = int(self.divisors[batch, node])
                    expected = s if axes == 2 else 1
                    if divisor != expected and bool(
                        (self.pairs[batch, node] != 0).any()
                    ):
                        raise ValueError(
                            "internal pair depends on the future state"
                        )
        self.bp_transitions = 0
        self.graph_replays = 0
        self._state_error = self.base.new_zeros(())
        self._iteration_graph: torch.cuda.CUDAGraph | None = None
        self._captured_error = self.base.new_zeros(())
        self._captured_transitions = 0

    def _lane_chunks(self) -> Iterator[tuple[int, int, torch.Tensor]]:
        for lo in range(0, self.config.states, self.state_chunk):
            hi = min(lo + self.state_chunk, self.config.states)
            yield lo, hi, self._indices[:, lo:hi]

    def _local(self, node: int, lo: int, hi: int) -> torch.Tensor:
        value = (
            self._local_cache[node, :, lo:hi] + self.scalings[:, node, None, :]
        )
        for batch, boundary in enumerate(self._boundary_nodes):
            if node == boundary:
                value[batch] += self._effective_boundary[batch, lo:hi]
        return value

    def _pair(self, node: int, indices: torch.Tensor) -> torch.Tensor:
        return self.pairs[:, node].permute(0, 3, 1, 2)[self._batch, indices]

    def _cache_suffix(self) -> None:
        s = self.config.states
        for batch, count in enumerate(self.counts):
            weights = self.base.new_full((s, s), -torch.inf)
            if count == s * s:
                weights.copy_(self.log_state[batch].reshape(s, s))
            elif count == s:
                weights[:, 0] = self.log_state[batch, :s]
            else:
                weights[0, 0] = self.log_state[batch, 0]
            self._effective_boundary[batch] = torch.logsumexp(
                weights[:, None, :] + self._future[batch][None, :, :],
                dim=-1,
            )
        self._suffix[-1].zero_()
        for lo, hi, indices in self._lane_chunks():
            for node in reversed(range(self.base.shape[1] - 1)):
                self._suffix[node, :, lo:hi] = torch.logsumexp(
                    self._pair(node, indices)
                    + (
                        self._local(node + 1, lo, hi)
                        + self._suffix[node + 1, :, lo:hi]
                    )[..., None, :],
                    dim=-1,
                )
                self.bp_transitions += 1

    def _sequential_sweep(self) -> None:
        self._cache_suffix()
        self._prefix.zero_()
        for node in range(self.base.shape[1]):
            marginal = self.base.new_full(
                (len(self.chains), self.base.shape[-1]), -torch.inf
            )
            for lo, hi, _ in self._lane_chunks():
                value = self._prefix[:, lo:hi] + self._local(node, lo, hi)
                self._belief[:, lo:hi] = value
                marginal = torch.logaddexp(
                    marginal,
                    torch.logsumexp(
                        value + self._suffix[node, :, lo:hi], dim=1
                    ),
                )
            adjustment = torch.zeros_like(marginal)
            indices = self._target_indices[node]
            adjustment.flatten().index_copy_(
                0,
                indices,
                self._target_logs[node]
                - marginal.flatten().index_select(0, indices),
            )
            self.scalings[:, node] += adjustment
            if node + 1 < self.base.shape[1]:
                for lo, hi, lanes in self._lane_chunks():
                    self._prefix[:, lo:hi] = torch.logsumexp(
                        (self._belief[:, lo:hi] + adjustment[:, None, :])[
                            ..., :, None
                        ]
                        + self._pair(node, lanes),
                        dim=-2,
                    )
                    self.bp_transitions += 1
        self._uniform_states()

    @torch.no_grad()
    def marginals(self) -> torch.Tensor:
        self._cache_suffix()
        self._prefix.zero_()
        result = torch.full_like(self.base, -torch.inf)
        for node in range(self.base.shape[1]):
            for lo, hi, indices in self._lane_chunks():
                value = self._prefix[:, lo:hi] + self._local(node, lo, hi)
                result[:, node] = torch.logaddexp(
                    result[:, node],
                    torch.logsumexp(
                        value + self._suffix[node, :, lo:hi], dim=1
                    ),
                )
                if node + 1 < self.base.shape[1]:
                    self._prefix[:, lo:hi] = torch.logsumexp(
                        value[..., :, None] + self._pair(node, indices),
                        dim=-2,
                    )
                    self.bp_transitions += 1
        return result.exp()

    def _uniform_states(self) -> None:
        forward = self._local_cache[0] + self.scalings[:, 0, None, :]
        terminal = self.base.new_empty(
            (len(self.chains), self.config.states, self.base.shape[-1])
        )
        for batch, boundary in enumerate(self._boundary_nodes):
            if boundary == 0:
                terminal[batch] = forward[batch]
        for node in range(self.base.shape[1] - 1):
            forward = (
                self._local_cache[node + 1]
                + self.scalings[:, node + 1, None, :]
                + torch.logsumexp(
                    forward[..., :, None]
                    + self.pairs[:, node].permute(0, 3, 1, 2),
                    dim=-2,
                )
            )
            self.bp_transitions += 1
            for batch, boundary in enumerate(self._boundary_nodes):
                if boundary == node + 1:
                    terminal[batch] = forward[batch]
        error = self.base.new_zeros(())
        for batch, count in enumerate(self.counts):
            # Recover every Z(a,b); never replace the joint target by
            # separate uniform marginals on the two secret axes.
            log_z = torch.logsumexp(
                terminal[batch][:, :, None] + self._future[batch][None, :, :],
                dim=1,
            )
            if count == self.config.states**2:
                z = log_z.flatten()
            elif count == self.config.states:
                z = log_z[:, 0]
            else:
                z = log_z[:1, 0]
            self.log_state[batch, :count] = -math.log(count) - z
            error = torch.maximum(
                error,
                ((self.log_state[batch, :count] + z).exp() - 1 / count)
                .abs()
                .amax(),
            )
        self._state_error.copy_(error)

    def _iteration_error(self) -> torch.Tensor:
        self._sequential_sweep()
        values = self.marginals()
        return torch.where(
            self.active[..., None], (values - self.targets).abs(), 0
        ).amax()

    def _capture_iteration(self) -> None:
        if math.ceil(self.config.states / self.state_chunk) > 4:
            raise MemoryError(
                "cuda_graph capture supports at most four state chunks; "
                "increase state_chunk explicitly; no truncation or fallback"
            )
        scalings = self.scalings.clone()
        states = self.log_state.clone()
        state_error = self._state_error.clone()
        transitions = self.bp_transitions
        current = torch.cuda.current_stream(self.device)
        stream = torch.cuda.Stream(device=self.device)
        if not isinstance(stream, torch.cuda.Stream):
            raise RuntimeError("CUDA did not allocate a usable capture stream")
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            self._iteration_error()
        current.wait_stream(stream)
        self.scalings.copy_(scalings)
        self.log_state.copy_(states)
        self._state_error.copy_(state_error)
        self.bp_transitions = transitions
        graph = torch.cuda.CUDAGraph()
        stream.wait_stream(current)
        with torch.cuda.graph(graph, stream=stream):
            error = self._iteration_error()
        self._captured_transitions = self.bp_transitions - transitions
        self.bp_transitions = transitions
        current.wait_stream(stream)
        self.scalings.copy_(scalings)
        self.log_state.copy_(states)
        self._state_error.copy_(state_error)
        self._iteration_graph = graph
        self._captured_error = error

    @torch.no_grad()
    def fit(self) -> BoundaryForestLaw:
        self._uniform_states()
        if self.use_cuda_graph:
            self._capture_iteration()
        for iteration in range(1, self.config.max_iter + 1):
            if self.use_cuda_graph:
                assert self._iteration_graph is not None
                self._iteration_graph.replay()
                error = self._captured_error
                self.bp_transitions += self._captured_transitions
                self.graph_replays += 1
            else:
                error = self._iteration_error()
            self.residual = float(error)
            self.state_residual = float(self._state_error)
            self.iterations = iteration
            residual = max(self.residual, self.state_residual)
            if not math.isfinite(self.residual) or not math.isfinite(
                self.state_residual
            ):
                raise FloatingPointError(
                    "optimized forest BP/IPF produced a non-finite residual"
                )
            if residual <= self.config.tolerance:
                return self
        warnings.warn(
            f"IPF did not converge after {self.iterations} sweeps "
            f"(residual={residual:.3g}); retaining the last iterate",
            RuntimeWarning,
            stacklevel=2,
        )
        return self

    def diagnostics(self) -> dict[str, Any]:
        return {
            **super().diagnostics(),
            "algorithm": "dilated-forest-boundary-contracted-bp-ipf-v3",
            "backend": "cuda_graph" if self.use_cuda_graph else "torch",
            "bp_transitions": self.bp_transitions,
            "graph_replays": self.graph_replays,
            "cuda_graph_enabled": self.use_cuda_graph,
            "message_state_lanes": self.config.states,
            "joint_secret_constraint_preserved": True,
            "message_cache_policy": (
                "terminal_future_state_elimination_cached_bp"
            ),
        }
