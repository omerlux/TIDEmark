"""Independent implementations of the two native masked-diffusion schedules.

LLaDA1: full bidirectional canvas, prompt-aligned blocks, fixed low-confidence
transfers or adaptive entropy-budget (EB) monotonic commits. Proposal noise
uses float64 exponential-race scores and the confidence-softmax convention.
Ragged blocks and nondivisible step budgets extend the upstream exact-block
restriction explicitly: proportional integer budgets preserve every step.

LLaDA2.1: absolute-position blocks (the first can contain prompt tokens),
block-causal attention and growing prefix windows, threshold commits with a
one-token fallback, and changed-token edits above editing_threshold. Padding
in the final native block participates in refinement but is never returned or
watermarked. steps is recorded, not capped or used as an NFE bound: the pinned
upstream implementation is threshold/max_post_steps driven.

EOS-aware stopping is enabled by default when EOS IDs are provided. LLaDA1
resolves every position before the first committed EOS. Deferred block
interventions finish and couple the native block before checking final EOS.
LLaDA2.1 resolves its active native canvas and observes a stable post-edit
forward before checking EOS. Exhausted edit budgets are not stability.
Disabling early_stop retains exact requested-length generation. Proposals and
intervention marginals exclude the reserved mask. When a tokenizer vocabulary
size is supplied, padded model vocabulary rows are excluded from both paths.
Token/commit interventions run AFTER native selection; they do not rerank it.
Explicit bias_logits baselines, in contrast, run BEFORE proposal/selection.
Bias and sampling callbacks are mutually exclusive; there is no fallback.
Block interventions use deferred first-update marginals, not LLaDA2.1's
production last-computed or first-stable boundary modes. They overwrite the
ready block once, without another forward or additional native editing.
Every generated position starts masked, so its first selected update is its
first mask-to-token commit in both loops. Later edits never replace that cached
marginal. Prompt/padding positions are excluded. Token/commit levels use
current update marginals, including edits; clean runs cache nothing.

Callback positions and public diagnostic positions are generated-relative.
public_blocks records generated-relative half-open [lo, hi) bounds with native
block identities. LLaDA2.1 keeps absolute native block_index values: its first
public block may have a nonzero index and fewer than block_length tokens.

Algorithms were independently written from inspected scheduling behavior; no
third-party implementation, runtime patch or production import is used here.
"""

from __future__ import annotations

import hashlib
import math
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import torch

Intervention = Callable[
    [torch.Tensor, list[int], int, int], tuple[list[int], dict[str, Any]]
]
LogitsBias = Callable[[torch.Tensor, torch.Tensor, int, int], torch.Tensor]


@dataclass(frozen=True)
class InterventionContext:
    """Pre-update observations and current logits with public origin/bounds."""

    tokens: torch.Tensor
    logits: torch.Tensor
    prompt_length: int
    blocks: tuple[tuple[int, int, int], ...]


ContextIntervention = Callable[
    [torch.Tensor, list[int], int, int, InterventionContext],
    tuple[list[int], dict[str, Any]],
]
SAMPLER_VERSION = "native-sampler-v3"
DRAW_SEED_POLICY = "sha256-request-event-v1"


@dataclass(frozen=True)
class SamplingConfig:
    family: str
    max_new_tokens: int = 256
    block_length: int = 32
    steps: int = 256
    input_temperature: float = 0.7
    proposal_temperature: float = 0.0
    threshold: float = 0.7
    editing_threshold: float = 0.5
    max_post_steps: int = 16
    level: str = "block"
    vocab_size: int | None = None
    sampler: str = "low_confidence"
    gamma_eb: float = 1.0
    early_stop: bool = True
    eos_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.family not in {"llada1", "llada21"}:
            raise ValueError("unknown model family")
        for name in ("max_new_tokens", "block_length", "steps"):
            value = getattr(self, name)
            if type(value) is not int or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if type(self.max_post_steps) is not int or self.max_post_steps < 0:
            raise ValueError("max_post_steps must be a nonnegative integer")
        for name in (
            "input_temperature",
            "proposal_temperature",
            "threshold",
            "editing_threshold",
            "gamma_eb",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not math.isfinite(value):
                raise ValueError(f"{name} must be finite")
        if self.input_temperature <= 0 or self.proposal_temperature < 0:
            raise ValueError("invalid input/proposal temperature")
        if self.gamma_eb < 0:
            raise ValueError("gamma_eb must be nonnegative")
        if self.sampler not in {"low_confidence", "eb"}:
            raise ValueError("sampler must be low_confidence or eb")
        if self.family == "llada21" and self.sampler == "eb":
            raise ValueError("EB is a LLaDA1 scheduler, not an LL21 edit rule")
        if type(self.early_stop) is not bool:
            raise ValueError("early_stop must be a boolean")
        if any(
            type(token) is not int or token < 0 for token in self.eos_token_ids
        ):
            raise ValueError("EOS token IDs must be nonnegative integers")
        if not 0 <= self.threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        if not 0 <= self.editing_threshold <= 1:
            raise ValueError("editing_threshold must be in [0, 1]")
        if self.level not in {"token", "commit", "block"}:
            raise ValueError("level must be token, commit or block")
        if self.vocab_size is not None and (
            type(self.vocab_size) is not int or self.vocab_size <= 0
        ):
            raise ValueError("vocab_size must be a positive integer")
        if self.family == "llada1" and self.sampler == "low_confidence":
            blocks = math.ceil(self.max_new_tokens / self.block_length)
            if not blocks <= self.steps <= self.max_new_tokens:
                raise ValueError(
                    "LLaDA1 steps must be between block count and token count"
                )


@dataclass(frozen=True)
class SampleResult:
    token_ids: list[int]
    diagnostics: dict[str, Any]


@dataclass
class _Trace:
    nfe: int = 0
    commits: int = 0
    edits: int = 0
    updates: list[dict[str, Any]] = field(default_factory=list)
    fits: list[dict[str, Any]] = field(default_factory=list)
    block_nfe: list[int] = field(default_factory=list)
    public_blocks: list[dict[str, int]] = field(default_factory=list)
    token_events: list[dict[str, Any]] = field(default_factory=list)
    observer: Callable[[dict[str, Any]], None] | None = None
    block_stable: list[bool] = field(default_factory=list)
    context_callback: ContextIntervention | None = None
    planned_blocks: tuple[tuple[int, int, int], ...] = ()
    last_logits: torch.Tensor | None = None
    neighbour_forwards: int = 0

    def emit(self, event: dict[str, Any]) -> None:
        self.token_events.append(event)
        if self.observer is not None:
            self.observer(event)


def _eos_position(
    tokens: torch.Tensor,
    start: int,
    end: int,
    config: SamplingConfig,
) -> int | None:
    if not config.early_stop or not config.eos_token_ids:
        return None
    active = tokens[0, start:end]
    matches = torch.zeros_like(active, dtype=torch.bool)
    for token in config.eos_token_ids:
        matches |= active == token
    positions = matches.nonzero().flatten()
    return start + int(positions[0]) if positions.numel() else None


def _eb_positions(
    entropy: torch.Tensor,
    masked: torch.Tensor,
    gamma: float,
) -> list[int]:
    """Research EB: longest ascending prefix with sum(H)-max(H) <= gamma."""
    ids = masked.nonzero().flatten()
    if not ids.numel():
        return []
    values, order = torch.sort(entropy[ids], stable=True)
    if not torch.isfinite(values).all():
        raise ValueError("EB entropy must be finite")
    count = int(((values.cumsum(0) - values.cummax(0).values) <= gamma).sum())
    return sorted(ids[order[: max(1, count)]].tolist())


def _budgets(widths: list[int], steps: int) -> list[int]:
    """Largest-remainder allocation with at least one step per block."""
    total = sum(widths)
    quotas = [steps * width / total for width in widths]
    budgets = [max(1, math.floor(quota)) for quota in quotas]
    while sum(budgets) > steps:
        index = max(
            (i for i, value in enumerate(budgets) if value > 1),
            key=lambda i: budgets[i] - quotas[i],
        )
        budgets[index] -= 1
    while sum(budgets) < steps:
        index = max(
            (i for i, width in enumerate(widths) if budgets[i] < width),
            key=lambda i: quotas[i] - budgets[i],
        )
        budgets[index] += 1
    return budgets


def _forward(
    model: Any,
    tokens: torch.Tensor,
    start: int,
    end: int,
    bias: LogitsBias | None,
    vocab_size: int | None,
    **kwargs: Any,
) -> torch.Tensor:
    logits = model(tokens, **kwargs).logits
    if logits.ndim != 3 or logits.shape[:2] != tokens.shape:
        raise ValueError("model must return logits shaped [1, T, V]")
    if vocab_size is not None:
        if logits.shape[-1] < vocab_size:
            raise ValueError("model vocabulary is smaller than the tokenizer")
        logits = logits[..., :vocab_size]
    if bias is not None:
        logits = bias(tokens.clone(), logits, start, end)
        if logits.ndim != 3 or logits.shape[:2] != tokens.shape:
            raise ValueError("bias_logits returned incompatible logits")
    return logits


def _propose(
    raw: torch.Tensor,
    mask_id: int,
    config: SamplingConfig,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    if not 0 <= mask_id < raw.shape[-1]:
        raise ValueError("mask_token_id is outside model vocabulary")
    scores = raw.clone()
    scores[..., mask_id] = -torch.inf
    if not torch.isfinite(scores).any(dim=-1).all():
        raise ValueError("proposal row has no finite non-mask candidate")
    temperature = config.proposal_temperature
    if config.family == "llada1":
        scores = scores.double()
        if temperature > 0:
            uniform = torch.rand(
                scores.shape,
                dtype=torch.float64,
                device=scores.device,
                generator=generator,
            ).clamp_min(torch.finfo(torch.float64).tiny)
            scores = scores.exp() / (-uniform.log()).pow(temperature)
            scores[..., mask_id] = -torch.inf
        proposed = scores.argmax(dim=-1)
        probabilities = scores.softmax(dim=-1)
    else:
        if temperature > 0:
            scores = scores / temperature
        probabilities = scores.softmax(dim=-1)
        if temperature == 0:
            proposed = scores.argmax(dim=-1)
        else:
            proposed = torch.multinomial(
                probabilities.reshape(-1, scores.shape[-1]),
                1,
                generator=generator,
            ).reshape(scores.shape[:-1])
    confidence = probabilities.gather(
        -1,
        proposed.unsqueeze(-1),
    ).squeeze(-1)
    if not torch.isfinite(confidence).all():
        raise ValueError("nonfinite native proposal confidence")
    entropy = None
    if config.sampler == "eb":
        entropy = -(probabilities * torch.log2(probabilities + 1e-10)).sum(-1)
    return proposed, confidence, entropy


def _marginals(
    raw: torch.Tensor,
    temperature: float,
    mask_id: int,
) -> torch.Tensor:
    scores = raw.float().clone()
    scores[..., mask_id] = -torch.inf
    probabilities = (scores / temperature).softmax(dim=-1)
    if not torch.isfinite(probabilities).all():
        raise ValueError("nonfinite intervention probabilities")
    return probabilities


def _fit(
    callback: Intervention,
    probabilities: torch.Tensor,
    positions: list[int],
    block: int,
    seed: int,
    mask_id: int,
    trace: _Trace,
    context: InterventionContext | None = None,
) -> torch.Tensor:
    event = len(trace.fits)
    digest = hashlib.sha256(f"{seed}:intervention:{event}".encode()).digest()
    draw_seed = int.from_bytes(digest[:8], "little") % 2**63
    if trace.context_callback is not None:
        if context is None:
            raise RuntimeError(
                "context intervention needs native observations"
            )
        sampled, information = trace.context_callback(
            probabilities,
            positions.copy(),
            block,
            draw_seed,
            context,
        )
    else:
        sampled, information = callback(
            probabilities,
            positions.copy(),
            block,
            draw_seed,
        )
    if (
        len(sampled) != len(positions)
        or any(type(token) is not int for token in sampled)
        or any(
            not 0 <= token < probabilities.shape[-1] or token == mask_id
            for token in sampled
        )
    ):
        raise ValueError("intervention must return valid non-mask token IDs")
    if not isinstance(information, dict):
        raise ValueError("intervention diagnostics must be a dictionary")
    # Do not export solver supports, keys, phases or arbitrary callback state.
    public = {
        name: information[name]
        for name in (
            "iterations",
            "converged",
            "residual",
            "fit_seconds",
            "retained_mass_min",
            "graph_replays",
            "edges",
            "marginal_preservation_at_temperature_one",
            "components",
            "secret_axes",
            "secret_axis_count",
            "parallel_chains",
            "state_chunk",
            "neighbour_chunk",
            "estimated_workspace_bytes",
            "token_residual",
            "state_residual",
            "cuda_graph_enabled",
            "joint_secret_constraint_preserved",
            "message_state_lanes",
            "bp_transitions",
            "latent_positions",
            "fixed_positions",
        )
        if name in information
        and type(information[name]) in (int, float, bool)
    }
    for name in (
        "algorithm",
        "backend",
        "message_cache_policy",
        "convergence_policy",
    ):
        if isinstance(information.get(name), str):
            public[name] = information[name]
    trace.fits.append(
        {
            "block_index": block,
            "positions": positions.copy(),
            "count": len(positions),
            "draw_seed": draw_seed,
            "diagnostics": public,
        }
    )
    return torch.tensor(
        sampled,
        dtype=torch.long,
        device=probabilities.device,
    )


def _update(
    tokens: torch.Tensor,
    proposed: torch.Tensor,
    raw: torch.Tensor,
    selected: list[int],
    *,
    prompt_length: int,
    generation_end: int,
    block: int,
    seed: int,
    mask_id: int,
    config: SamplingConfig,
    callback: Intervention | None,
    cache: dict[int, torch.Tensor],
    trace: _Trace,
    context_tokens: torch.Tensor | None = None,
) -> None:
    """selected, proposed and raw use absolute canvas coordinates."""
    live = [
        position
        for position in selected
        if prompt_length <= position < generation_end
    ]
    old = tokens[0, live].clone()
    context = None
    if trace.context_callback is not None:
        context = InterventionContext(
            (tokens if context_tokens is None else context_tokens).clone(),
            raw,
            prompt_length,
            trace.planned_blocks,
        )
    tokens[0, selected] = proposed[0, selected]
    if callback is not None and live:
        if config.level == "block":
            missing = [position for position in live if position not in cache]
            if missing:
                probabilities = _marginals(
                    raw[0, missing],
                    config.input_temperature,
                    mask_id,
                )
                for position, row in zip(missing, probabilities, strict=True):
                    cache[position] = row.clone()
        else:
            groups = (
                [[position] for position in live]
                if config.level == "token"
                else [live]
            )
            for positions in groups:
                probabilities = _marginals(
                    raw[0, positions],
                    config.input_temperature,
                    mask_id,
                )
                tokens[0, positions] = _fit(
                    callback,
                    probabilities,
                    [position - prompt_length for position in positions],
                    block,
                    seed,
                    mask_id,
                    trace,
                    context,
                )
    if live:
        commits = int((old == mask_id).sum())
        edits = int(((old != mask_id) & (old != tokens[0, live])).sum())
        trace.commits += commits
        trace.edits += edits
        trace.updates.append(
            {
                "nfe": trace.nfe,
                "block_index": block,
                "positions": [position - prompt_length for position in live],
                "commits": commits,
                "edits": edits,
            }
        )
        trace.emit(
            {
                "nfe": trace.nfe,
                "block_index": block,
                "phase": (
                    "native_provisional"
                    if callback is not None and config.level == "block"
                    else "accepted"
                ),
                "positions": [position - prompt_length for position in live],
                "token_ids": tokens[0, live].tolist(),
                "commits": commits,
                "edits": edits,
            }
        )


def _finish_block(
    tokens: torch.Tensor,
    positions: list[int],
    cache: dict[int, torch.Tensor],
    callback: Intervention | None,
    config: SamplingConfig,
    block: int,
    seed: int,
    mask_id: int,
    trace: _Trace,
    prompt_length: int,
) -> None:
    if callback is not None and config.level == "block":
        probabilities = torch.stack(
            [cache[position] for position in positions]
        )
        context = None
        if trace.context_callback is not None:
            if trace.last_logits is None:
                raise RuntimeError("block intervention needs closing logits")
            context = InterventionContext(
                tokens.clone(),
                trace.last_logits,
                prompt_length,
                trace.planned_blocks,
            )
        tokens[0, positions] = _fit(
            callback,
            probabilities,
            [position - prompt_length for position in positions],
            block,
            seed,
            mask_id,
            trace,
            context,
        )
        trace.emit(
            {
                "nfe": trace.nfe,
                "block_index": block,
                "phase": "block_ready",
                "positions": [
                    position - prompt_length for position in positions
                ],
                "token_ids": tokens[0, positions].tolist(),
            }
        )
    cache.clear()
    trace.last_logits = None


def _llada1(
    model: Any,
    tokens: torch.Tensor,
    prompt_length: int,
    config: SamplingConfig,
    mask_id: int,
    seed: int,
    generator: torch.Generator,
    callback: Intervention | None,
    bias: LogitsBias | None,
    trace: _Trace,
) -> int:
    length = config.max_new_tokens
    widths = [
        min(config.block_length, length - offset)
        for offset in range(0, length, config.block_length)
    ]
    budgets = (
        _budgets(widths, config.steps)
        if config.sampler == "low_confidence"
        else widths
    )
    start = prompt_length
    for block, (width, budget) in enumerate(zip(widths, budgets, strict=True)):
        end = start + width
        trace.public_blocks.append(
            {
                "block_index": block,
                "lo": start - prompt_length,
                "hi": end - prompt_length,
            }
        )
        cache: dict[int, torch.Tensor] = {}
        before_nfe = trace.nfe
        step = 0
        limit = end
        deferred = callback is not None and config.level == "block"
        while bool((tokens[0, start:limit] == mask_id).any()):
            raw = _forward(
                model,
                tokens,
                start,
                end,
                bias,
                config.vocab_size,
            )
            trace.nfe += 1
            if trace.context_callback is not None:
                trace.last_logits = raw
            proposed, confidence, entropy = _propose(
                raw,
                mask_id,
                config,
                generator,
            )
            remaining = tokens[0, start:limit] == mask_id
            if config.sampler == "eb":
                if entropy is None:
                    raise RuntimeError("missing EB entropy")
                selected = [
                    start + position
                    for position in _eb_positions(
                        entropy[0, start:limit],
                        remaining,
                        config.gamma_eb,
                    )
                ]
            else:
                count = min(
                    width // budget + int(step < width % budget),
                    int(remaining.sum()),
                )
                priorities = confidence[0, start:limit].masked_fill(
                    ~remaining,
                    -torch.inf,
                )
                selected = sorted(
                    (priorities.topk(count).indices + start).tolist(),
                )
            _update(
                tokens,
                proposed,
                raw,
                selected,
                prompt_length=prompt_length,
                generation_end=tokens.shape[1],
                block=block,
                seed=seed,
                mask_id=mask_id,
                config=config,
                callback=callback,
                cache=cache,
                trace=trace,
            )
            step += 1
            if not deferred:
                eos = _eos_position(tokens, start, limit, config)
                if eos is not None:
                    limit = eos + 1
                    tokens[0, limit:] = tokens[0, eos]
        _finish_block(
            tokens,
            list(range(start, limit)),
            cache,
            callback,
            config,
            block,
            seed,
            mask_id,
            trace,
            prompt_length,
        )
        trace.block_nfe.append(trace.nfe - before_nfe)
        trace.block_stable.append(True)
        eos = _eos_position(tokens, start, limit, config)
        if eos is not None:
            return eos + 1
        start = end
    return tokens.shape[1]


def _llada21(
    model: Any,
    tokens: torch.Tensor,
    prompt_length: int,
    config: SamplingConfig,
    mask_id: int,
    seed: int,
    generator: torch.Generator,
    callback: Intervention | None,
    bias: LogitsBias | None,
    trace: _Trace,
) -> int:
    width = config.block_length
    generation_end = prompt_length + config.max_new_tokens
    for block in range(prompt_length // width, tokens.shape[1] // width):
        start, end = block * width, (block + 1) * width
        trace.public_blocks.append(
            {
                "block_index": block,
                "lo": max(start, prompt_length) - prompt_length,
                "hi": min(end, generation_end) - prompt_length,
            }
        )
        window = tokens[:, :end]
        positions = torch.arange(end, device=tokens.device)
        # Preserve the pinned upstream's numeric 0/1 bf16 attention mask.
        attention = (
            positions[:, None] // width >= positions[None, :] // width
        ).to(torch.bfloat16)[None, None]
        position_ids = positions[None]
        cache: dict[int, torch.Tensor] = {}
        post_steps = 0
        before_nfe = trace.nfe
        stable = False
        while True:
            active = window[0, start:end]
            masked = active == mask_id
            had_masks = bool(masked.any())
            if not had_masks:
                post_steps += 1
                if post_steps > config.max_post_steps:
                    break
            raw = _forward(
                model,
                window,
                start,
                end,
                bias,
                config.vocab_size,
                attention_mask=attention,
                position_ids=position_ids,
                output_attentions=False,
                use_cache=False,
            )
            trace.nfe += 1
            if trace.context_callback is not None:
                if end < generation_end:
                    all_positions = torch.arange(
                        tokens.shape[1],
                        device=tokens.device,
                    )
                    full_attention = (
                        all_positions[:, None] // width
                        >= all_positions[None, :] // width
                    ).to(torch.bfloat16)[None, None]
                    neighbour_logits = _forward(
                        model,
                        tokens,
                        start,
                        end,
                        None,
                        config.vocab_size,
                        attention_mask=full_attention,
                        position_ids=all_positions[None],
                        output_attentions=False,
                        use_cache=False,
                    )
                    trace.nfe += 1
                    trace.neighbour_forwards += 1
                    raw = torch.cat(
                        (raw, neighbour_logits[:, end:]),
                        dim=1,
                    )
                trace.last_logits = raw
            proposals, confidence, _ = _propose(
                raw[:, start:end],
                mask_id,
                config,
                generator,
            )
            scores = confidence[0]
            commits = masked & (scores > config.threshold)
            if had_masks and not bool(commits.any()):
                priorities = scores.masked_fill(~masked, -torch.inf)
                commits[priorities.argmax()] = True
            editable = (
                ~masked
                & (positions[start:end] >= prompt_length)
                & (proposals[0] != active)
                & (scores > config.editing_threshold)
            )
            selected = (
                (commits | editable).nonzero().flatten() + start
            ).tolist()
            before_update = active.clone()
            all_proposals = window.clone()
            all_proposals[:, start:end] = proposals
            _update(
                window,
                all_proposals,
                raw,
                selected,
                prompt_length=prompt_length,
                generation_end=generation_end,
                block=block,
                seed=seed,
                mask_id=mask_id,
                config=config,
                callback=callback,
                cache=cache,
                trace=trace,
                context_tokens=tokens,
            )
            if not had_masks and torch.equal(
                before_update,
                window[0, start:end],
            ):
                stable = True
                break
        eos = _eos_position(
            tokens,
            max(start, prompt_length),
            min(end, generation_end),
            config,
        )
        if eos is not None and not stable:
            raise RuntimeError(
                "LLaDA2.1 EOS canvas did not stabilize within "
                "--max-post-steps; "
                "increase the explicit edit budget or disable early stopping"
            )
        live = list(range(max(start, prompt_length), min(end, generation_end)))
        _finish_block(
            tokens,
            live,
            cache,
            callback,
            config,
            block,
            seed,
            mask_id,
            trace,
            prompt_length,
        )
        trace.block_nfe.append(trace.nfe - before_nfe)
        trace.block_stable.append(stable)
        eos = _eos_position(
            tokens,
            max(start, prompt_length),
            min(end, generation_end),
            config,
        )
        if eos is not None:
            if not stable:
                raise RuntimeError("EOS requires a stabilized native canvas")
            return eos + 1
        if not stable and config.max_post_steps:
            warnings.warn(
                "LLaDA2.1 edit budget exhausted without stable native canvas",
                RuntimeWarning,
                stacklevel=3,
            )
    return generation_end


@torch.no_grad()
def sample(
    model: Any,
    prompt_ids: torch.Tensor,
    *,
    mask_token_id: int,
    config: SamplingConfig,
    seed: int,
    intervene: Intervention | None = None,
    bias_logits: LogitsBias | None = None,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    context_intervene: ContextIntervention | None = None,
) -> SampleResult:
    """Decode one prompt without mutating it or the model.

    Callback positions are generated-relative offsets. block_index is native:
    generated-relative for LLaDA1, absolute for LLaDA2.1. public_blocks
    maps each identity to generated-relative half-open bounds; do not derive
    LLaDA2.1 identities using generated_position // block_length. bias_logits
    still receives absolute active_start/active_end and full model tensors.
    Callbacks receive independently addressed request/event draw seeds, not
    the same restarted request stream. Watermark keys never participate in
    draw-seed derivation. Native proposals use a separate torch.Generator.
    """
    if intervene is not None and bias_logits is not None:
        raise ValueError("intervene and bias_logits are mutually exclusive")
    if context_intervene is not None and intervene is None:
        raise ValueError("context_intervene requires a sampling intervention")
    if intervene is not None and not callable(intervene):
        raise TypeError("intervene must be callable")
    if bias_logits is not None and not callable(bias_logits):
        raise TypeError("bias_logits must be callable")
    if on_event is not None and not callable(on_event):
        raise TypeError("on_event must be callable")
    if (
        prompt_ids.ndim != 2
        or prompt_ids.shape[0] != 1
        or prompt_ids.dtype != torch.long
    ):
        raise ValueError(
            "prompt_ids must be a torch.long tensor shaped [1, P]"
        )
    if type(mask_token_id) is not int or mask_token_id < 0:
        raise ValueError("mask_token_id must be a nonnegative integer")
    if type(seed) is not int or not 0 <= seed < 2**63:
        raise ValueError("seed must be an integer in [0, 2**63)")
    if bool((prompt_ids == mask_token_id).any()):
        raise ValueError("prompt must not contain the reserved mask token")
    if bool((prompt_ids < 0).any()):
        raise ValueError("prompt token IDs must be nonnegative")
    if config.vocab_size is not None and (
        mask_token_id >= config.vocab_size
        or bool((prompt_ids >= config.vocab_size).any())
        or any(token >= config.vocab_size for token in config.eos_token_ids)
    ):
        raise ValueError(
            "mask or prompt token IDs exceed tokenizer vocabulary"
        )
    if mask_token_id in config.eos_token_ids:
        raise ValueError("reserved mask must not be an EOS token")
    prompt_length = prompt_ids.shape[1]
    total = prompt_length + config.max_new_tokens
    if config.family == "llada21":
        total = math.ceil(total / config.block_length) * config.block_length
    tokens = torch.full(
        (1, total),
        mask_token_id,
        dtype=torch.long,
        device=prompt_ids.device,
    )
    tokens[:, :prompt_length] = prompt_ids
    generator = torch.Generator(device=tokens.device).manual_seed(seed)
    blocks = []
    lo = 0
    first_block = (
        prompt_length // config.block_length
        if config.family == "llada21"
        else 0
    )
    first_width = (
        config.block_length - prompt_length % config.block_length
        if config.family == "llada21"
        else config.block_length
    )
    while lo < config.max_new_tokens:
        hi = min(
            lo + (first_width if not blocks else config.block_length),
            config.max_new_tokens,
        )
        blocks.append((first_block + len(blocks), lo, hi))
        lo = hi
    trace = _Trace(
        observer=on_event,
        context_callback=context_intervene,
        planned_blocks=tuple(blocks),
    )
    loop = _llada1 if config.family == "llada1" else _llada21
    output_end = loop(
        model,
        tokens,
        prompt_length,
        config,
        mask_token_id,
        seed,
        generator,
        intervene,
        bias_logits,
        trace,
    )
    output = tokens[0, prompt_length:output_end]
    if bool((output == mask_token_id).any()):
        raise RuntimeError("native schedule left unresolved output masks")
    geometry = list(trace.public_blocks)
    while geometry[-1]["hi"] < config.max_new_tokens:
        previous = geometry[-1]
        geometry.append(
            {
                "block_index": previous["block_index"] + 1,
                "lo": previous["hi"],
                "hi": min(
                    previous["hi"] + config.block_length,
                    config.max_new_tokens,
                ),
            }
        )
    stop_reason = (
        "eos"
        if _eos_position(tokens, prompt_length, output_end, config) is not None
        else "max_new_tokens"
    )
    trace.emit(
        {
            "nfe": trace.nfe,
            "phase": "finished",
            "positions": list(range(len(output))),
            "token_ids": output.tolist(),
            "stop_reason": stop_reason,
        }
    )
    if config.family == "llada21":
        steps_semantics = (
            "unused upstream argument; threshold/post-edit driven"
        )
    elif config.sampler == "eb":
        steps_semantics = (
            "unused fixed-schedule argument; entropy-budget driven"
        )
    elif config.early_stop and config.eos_token_ids:
        steps_semantics = "fixed schedule upper bound with EOS stopping"
    else:
        steps_semantics = "exact total forward budget"
    return SampleResult(
        output.tolist(),
        {
            "family": config.family,
            "logit_canvas_policy": (
                "native_prefix_plus_full_canvas_neighbour_forward"
                if context_intervene is not None and config.family == "llada21"
                else "native"
            ),
            "sampler_version": SAMPLER_VERSION,
            "intervention_seed_policy": DRAW_SEED_POLICY,
            "seed": seed,
            "native_nfe": trace.nfe,
            "neighbour_nfe": trace.neighbour_forwards,
            "nfe_by_block": trace.block_nfe,
            "public_blocks": geometry,
            "requested_steps": config.steps,
            "steps_semantics": steps_semantics,
            "committed_tokens": trace.commits,
            "edited_tokens": trace.edits,
            "update_events": trace.updates,
            "fit_events": trace.fits,
            "fit_count": len(trace.fits),
            "sampler": config.sampler,
            "gamma_eb": config.gamma_eb if config.sampler == "eb" else None,
            "stop_reason": stop_reason,
            "canvas_stable_by_block": trace.block_stable,
            "token_events": trace.token_events,
            "source_strategy": "deferred_first_update"
            if (intervene is not None and config.level == "block")
            else "selected_update",
        },
    )
