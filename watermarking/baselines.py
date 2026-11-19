"""Timing-independent controls and optional, unmodified upstream baselines."""

from __future__ import annotations

import math
from dataclasses import dataclass
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .dmark import DMarkBitmapArtifact, DMarkWatermark, read_bitmap_metadata
from .io import canonical_method
from .sampler import InterventionContext
from .scores import dilated_span
from .transport import TransportConfig, couple, retained_probabilities


def keyed_uniforms(position: int, key: int, tokens: list[int]) -> np.ndarray:
    """Replay PCG64 vocabulary draws sparsely, independent of the device."""
    if position < 0 or any(token < 0 for token in tokens):
        raise ValueError("positions and token IDs must be nonnegative")
    seed = abs(15485863 * (position + 1) + 32452867 * key) % (2**63 - 1)
    bit_generator = np.random.PCG64(seed)
    rng = np.random.Generator(bit_generator)
    values: dict[int, float] = {}
    next_index = 0
    for token in sorted(set(tokens)):
        bit_generator.advance(token - next_index)
        values[token] = float(rng.random())
        next_index = token + 1
    return np.asarray([values[token] for token in tokens])


@dataclass(frozen=True)
class MarkingConfig:
    method: str
    level: str
    topology: str
    key: int
    transport: TransportConfig
    gamma: float = 0.5
    delta: float = 2.0
    dmark_bitmap: str | None = None
    dmark_strategy: str = "bidirectional"
    context_temperature: float = 0.5
    dilation_stride: int = 5
    input_temperature: float = 0.7

    def __post_init__(self) -> None:
        object.__setattr__(self, "method", canonical_method(self.method))
        if self.method not in {
            "clean",
            "native_clean",
            "hw",
            "tidemark",
            "kgw",
            "gumbel",
            "dmark",
            "wmdlm",
        }:
            raise ValueError(f"unknown method: {self.method}")
        if self.level not in {"token", "block", "commit"}:
            raise ValueError("level must be token, block or commit")
        if self.topology == "dilated":
            if self.method not in {"tidemark", "clean"}:
                raise ValueError(
                    "dilated topology supports TIDEmark/clean only"
                )
            if self.transport.normalization != "table":
                raise ValueError("exact dilated fitting supports Table only")
            if self.transport.output_temperature != 1:
                raise ValueError(
                    "dilated fitting requires output temperature1"
                )
        if self.topology not in {
            "chain",
            "balanced",
            "middle_star",
            "dilated",
        }:
            raise ValueError("unknown topology")
        if type(self.dilation_stride) is not int or self.dilation_stride < 1:
            raise ValueError("dilation_stride must be a positive integer")
        if (
            not math.isfinite(self.input_temperature)
            or self.input_temperature <= 0
        ):
            raise ValueError("input_temperature must be positive and finite")
        if (
            self.method == "tidemark"
            and self.level == "token"
            and self.topology != "dilated"
        ):
            raise ValueError(
                "pair-only TIDEmark has no signal on singleton tokens"
            )
        if self.level == "commit" and self.topology not in {
            "chain",
            "dilated",
        }:
            raise ValueError(
                "commit-time TIDEmark uses the selected-position Chain"
            )
        if not math.isfinite(self.gamma) or not 0 < self.gamma < 1:
            raise ValueError("gamma must be finite and in (0, 1)")
        if not math.isfinite(self.delta) or self.delta < 0:
            raise ValueError("delta must be finite and nonnegative")
        if (
            not math.isfinite(self.context_temperature)
            or self.context_temperature <= 0
        ):
            raise ValueError("context temperature must be positive and finite")
        if self.method == "dmark" and not self.dmark_bitmap:
            raise ValueError("DMark requires a packed bitmap directory")
        if self.method == "dmark" and self.dmark_strategy not in {
            "bidirectional",
            "predict-bidirectional",
        }:
            raise ValueError("unknown DMark strategy")
        if self.method == "wmdlm" and self.key != 42:
            raise ValueError(
                "the pinned WM-DLM upstream has a fixed key of 42"
            )
        if self.method == "wmdlm" and (
            self.gamma != 0.25 or self.delta != 2.0
        ):
            raise ValueError("WM-DLM's fixed recipe requires gamma0.25/delta2")
        if self.method in {"dmark", "wmdlm"} and self.level != "token":
            raise ValueError("upstream logit baselines use --level token")


def load_wmdlm(tokenizer: Any, device: str, temperature: float) -> Any:
    """Use the upstream expected-context booster, not a local imitation."""
    try:
        upstream = import_module(
            "dlm_watermark.watermarks.diffusion_watermark"
        )
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "WM-DLM requires the separately installed dlm_watermark package. "
            "See README for its pinned source and licensing boundary."
        ) from exc
    processor = upstream.OurWatermark(
        tokenizer=tokenizer,
        device=device,
        delta=2.0,
        enforce_kl=False,
        convolution_kernel=[-1],
        greenlist_type="bernoulli",
        greenlist_params={"gamma": 0.25},
        topk=50,
        n_iter=1,
        seeding_scheme="sumhash",
        booster_only=False,
        greenify_only=False,
    )
    processor.set_temperature(temperature)
    return processor


def validate_baseline_dependencies(config: MarkingConfig) -> None:
    """Check upstream requirements before allocating model weights."""
    packages = {"wmdlm": "dlm_watermark"}
    package = packages.get(config.method)
    if package is not None and find_spec(package) is None:
        raise RuntimeError(
            f"{config.method} requires the separately installed {package} "
            "package; see README for its upstream source."
        )
    if config.method == "dmark":
        bitmap = Path(config.dmark_bitmap or "")
        if not bitmap.exists():
            raise FileNotFoundError(f"DMark bitmap not found: {bitmap}")
        if not bitmap.is_dir():
            raise ValueError("DMark requires a packed bitmap directory")
        for name in ("metadata.json", "bitmap_row.bin", "bitmap_col.bin"):
            if not (bitmap / name).is_file():
                raise FileNotFoundError(
                    f"missing DMark artifact: {bitmap / name}"
                )
        metadata, _ = read_bitmap_metadata(bitmap)
        metadata.validate_config(key=config.key, gamma=config.gamma)


def load_dmark(config: MarkingConfig, vocab_size: int) -> DMarkWatermark:
    """Load project-owned packed storage without regenerating the CUDA law."""
    bitmap = DMarkBitmapArtifact(config.dmark_bitmap or "")
    try:
        bitmap.validate_config(
            key=config.key, gamma=config.gamma, vocab_size=vocab_size
        )
    except ValueError:
        bitmap.close()
        raise
    return DMarkWatermark(config, bitmap, vocab_size)


class Marker:
    """A sampling callback, or a native logit callback for upstream methods."""

    def __init__(
        self,
        config: MarkingConfig,
        *,
        tokenizer: Any,
        mask_token_id: int,
        device: str,
    ) -> None:
        self.config = config
        self.mask_token_id = mask_token_id
        self.vocab_size = len(tokenizer)
        self.upstream: Any = None
        self.pair_edges = 0
        if config.method == "dmark":
            self.upstream = load_dmark(config, self.vocab_size)
        elif config.method == "wmdlm":
            self.upstream = load_wmdlm(
                tokenizer,
                device,
                config.context_temperature,
            )
            self.upstream.set_mask_token(mask_token_id)

    def intervene(
        self,
        probabilities: torch.Tensor,
        positions: list[int],
        block_index: int,
        seed: int,
    ) -> tuple[list[int], dict[str, Any]]:
        config = self.config
        if config.topology == "dilated" and config.method == "tidemark":
            raise ValueError("dilated sampling requires native graph context")
        if config.method in {"hw", "tidemark"}:
            if config.method == "tidemark":
                self.pair_edges += max(0, len(positions) - 1)
            result = couple(
                probabilities,
                positions,
                block_index=block_index,
                key=config.key,
                seed=seed,
                config=config.transport,
                topology=config.topology,
                unary=config.method == "hw",
                secret_mode=(
                    "position"
                    if config.method == "hw" and config.level == "token"
                    else "shared_block"
                ),
            )
            result.diagnostics["retained_mass_min"] = min(
                result.diagnostics["support_masses"]
            )
            return result.token_ids, result.diagnostics
        if config.method not in {"clean", "kgw", "gumbel"}:
            raise ValueError("this method does not use a sampling callback")
        rng = np.random.default_rng(seed)
        tokens = []
        masses = []
        supported = retained_probabilities(
            probabilities,
            top_p=config.transport.top_p,
            cap=config.transport.cap,
        )
        for position, original, target in zip(
            positions,
            probabilities,
            supported,
            strict=True,
        ):
            ids = torch.nonzero(target > 0, as_tuple=True)[0]
            masses.append(float(original[ids].sum()))
            log_weights = target[ids].log()
            uniforms = keyed_uniforms(position, config.key, ids.tolist())
            if config.method == "kgw":
                green = torch.from_numpy(uniforms < config.gamma).to(
                    log_weights.device,
                )
                log_weights = log_weights + config.delta * green
            log_weights = (
                log_weights - log_weights.max()
            ) / config.transport.output_temperature
            rates = torch.softmax(log_weights, 0).cpu().numpy()
            if config.method == "gumbel":
                with np.errstate(divide="ignore"):
                    arrivals = np.log(-np.log(uniforms)) - (
                        log_weights.cpu().numpy()
                    )
                chosen = int(np.argmin(arrivals))
            else:
                chosen = int(rng.choice(len(ids), p=rates))
            tokens.append(int(ids[chosen]))
        return tokens, {
            "method": config.method,
            "retained_mass_min": min(masses),
            "solver_applied": False,
        }

    def intervene_context(
        self,
        probabilities: torch.Tensor,
        positions: list[int],
        block_index: int,
        seed: int,
        context: InterventionContext,
    ) -> tuple[list[int], dict[str, Any]]:
        """Fit selected tokens with fixed/latent public neighbours."""
        from .dilated_transport import fit_dilated

        config = self.config
        selected = dict(zip(positions, probabilities, strict=True))
        length = context.blocks[-1][2]
        edges = dilated_span(
            positions,
            generated_length=length,
            prompt_length=context.prompt_length,
            blocks=context.blocks,
            stride=config.dilation_stride,
        )
        neighbors = {
            position for edge in edges for position in (edge.left, edge.right)
        } - set(positions)
        fixed: dict[int, int] = {}
        latent: dict[int, torch.Tensor] = {}
        for position in sorted(neighbors):
            absolute = context.prompt_length + position
            token = int(context.tokens[0, absolute])
            if token != self.mask_token_id:
                fixed[position] = token
            else:
                if absolute >= context.logits.shape[1]:
                    raise ValueError(
                        "current logits do not cover future neighbour"
                    )
                logits = context.logits[0, absolute].float().clone()
                logits[self.mask_token_id] = -torch.inf
                latent[position] = torch.softmax(
                    logits / config.input_temperature,
                    dim=-1,
                )
        result = fit_dilated(
            selected,
            latent,
            fixed,
            edges,
            config=config.transport,
            key=config.key,
            seed=seed,
        )
        result.diagnostics["retained_mass_min"] = min(
            float(
                selected[position][
                    result.diagnostics["support_token_ids"][index]
                ].sum()
            )
            for index, position in enumerate(sorted(selected))
        )
        self.pair_edges += len(edges)
        return result.token_ids, result.diagnostics

    def bias_logits(
        self,
        tokens: torch.Tensor,
        logits: torch.Tensor,
        active_start: int,
        active_end: int,
    ) -> torch.Tensor:
        if self.upstream is None:
            raise RuntimeError("no upstream logit processor was loaded")
        if self.config.method == "wmdlm":
            boosted, _ = self.upstream.watermark_logits(tokens, logits)
            return boosted
        if self.config.method != "dmark":
            raise ValueError("only upstream baselines use the logit callback")
        result = logits.clone()
        strategy = self.config.dmark_strategy
        predicted = strategy == "predict-bidirectional"
        if strategy not in {"bidirectional", "predict-bidirectional"}:
            raise ValueError("unknown DMark strategy")
        for position in range(active_start, active_end):
            for neighbor, accessor in (
                (position - 1, self.upstream.bitmap.get_row),
                (position + 1, self.upstream.bitmap.get_col),
            ):
                if not 0 <= neighbor < tokens.shape[1]:
                    continue
                token = int(tokens[0, neighbor])
                if token == self.mask_token_id:
                    if not predicted:
                        continue
                    token = int(logits[0, neighbor].argmax())
                bias = accessor(token)[: logits.shape[-1]].to(
                    device=logits.device,
                    dtype=logits.dtype,
                )
                result[0, position] += self.config.delta * bias
        return result
