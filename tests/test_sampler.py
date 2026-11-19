"""CPU fixtures for scheduling, callback boundaries and standalone imports."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from watermarking.baselines import Marker, MarkingConfig
from watermarking.models import MODEL_SPECS, load_model
from watermarking.sampler import SamplingConfig, _eb_positions, sample
from watermarking.transport import TransportConfig

MASK = 5


def test_dilated_marker_requires_context_not_single_state_generation() -> None:
    config = MarkingConfig(
        "tidemark", "commit", "dilated", 42, TransportConfig()
    )
    marker = Marker(
        config,
        tokenizer=list(range(6)),
        mask_token_id=MASK,
        device="cpu",
    )
    with pytest.raises(ValueError, match="native graph context"):
        marker.intervene(torch.full((1, 6), 1 / 6), [0], 0, 42)


def test_dilated_marker_accepts_explicit_graph_backend_without_fallback():
    marking = MarkingConfig(
        "tidemark",
        "commit",
        "dilated",
        42,
        TransportConfig(backend="cuda_graph"),
    )
    assert marking.transport.backend == "cuda_graph"
    with pytest.raises(ValueError, match="Table"):
        MarkingConfig(
            "tidemark",
            "block",
            "dilated",
            42,
            TransportConfig(backend="cuda_graph", normalization="joint"),
        )


def test_context_fit_retains_graph_telemetry_not_secret_arrays():
    def ordinary(*args):
        raise AssertionError("context path expected")

    def contextual(probabilities, positions, block, seed, context):
        return [1] * len(positions), {
            "algorithm": "fixture-graph",
            "backend": "cuda_graph",
            "graph_replays": 3,
            "cuda_graph_enabled": True,
            "joint_secret_constraint_preserved": True,
            "message_state_lanes": 256,
            "bp_transitions": 12,
            "convergence_policy": "diagnostic_sample_final_finite_iterate",
            "secret_addresses": [(0, 0)],
            "states": [7],
            "support_token_ids": [[1]],
        }

    result = sample(
        FakeModel(),
        torch.tensor([[3, 4]]),
        mask_token_id=MASK,
        config=SamplingConfig(
            "llada1",
            max_new_tokens=4,
            block_length=4,
            steps=4,
        ),
        seed=42,
        intervene=ordinary,
        context_intervene=contextual,
    )
    diagnostic = result.diagnostics["fit_events"][0]["diagnostics"]
    assert diagnostic["algorithm"] == "fixture-graph"
    assert diagnostic["backend"] == "cuda_graph"
    assert diagnostic["graph_replays"] == 3
    assert diagnostic["cuda_graph_enabled"] is True
    assert diagnostic["joint_secret_constraint_preserved"] is True
    assert (
        not {"secret_addresses", "states", "support_token_ids"}
        & diagnostic.keys()
    )


@pytest.mark.parametrize("family", ["llada1", "llada21"])
@pytest.mark.parametrize("level", ["block", "commit"])
def test_context_callback_sees_prompt_future_and_immutable_selected_snapshot(
    family,
    level,
):
    seen = []
    model = FakeModel()
    prompt = torch.tensor([[3, 4]])

    def ordinary(*args):
        raise AssertionError(
            "context path must not use a single-state callback"
        )

    def contextual(probabilities, positions, block, seed, context):
        assert context.tokens.shape[1] == context.logits.shape[1]
        assert context.tokens[0, :2].tolist() == [3, 4]
        assert context.blocks[-1][2] == 8
        if block == 0:
            assert context.tokens[0, -1] == MASK
        seen.append((positions, context.tokens.clone()))
        return [2] * len(positions), {"edges": 1}

    result = sample(
        model,
        prompt,
        mask_token_id=MASK,
        config=SamplingConfig(
            family,
            max_new_tokens=8,
            block_length=4,
            steps=8,
            level=level,
            threshold=0,
            max_post_steps=0,
        ),
        seed=42,
        intervene=ordinary,
        context_intervene=contextual,
    )
    assert result.token_ids == [2] * 8
    assert seen
    assert all(position < 8 for positions, _ in seen for position in positions)
    if family == "llada21":
        assert result.diagnostics["neighbour_nfe"] > 0
    else:
        assert result.diagnostics["neighbour_nfe"] == 0


class FakeModel:
    def __init__(
        self,
        changing: bool = False,
        mask_dominant: bool = False,
    ) -> None:
        self.inputs: list[torch.Tensor] = []
        self.options: list[dict] = []
        self.changing = changing
        self.mask_dominant = mask_dominant

    def __call__(self, tokens: torch.Tensor, **kwargs) -> SimpleNamespace:
        self.inputs.append(tokens.clone())
        self.options.append(kwargs)
        logits = torch.zeros((*tokens.shape, 6))
        for position in range(tokens.shape[1]):
            token = 1 + int(self.changing and len(self.inputs) % 2 == 0)
            logits[0, position, token] = 2 + position / 10
        if self.mask_dominant:
            logits[:, :, MASK] = 100
        return SimpleNamespace(logits=logits)


def decode(
    model: FakeModel,
    family: str = "llada1",
    *,
    prompt: torch.Tensor | None = None,
    callback=None,
    bias=None,
    **options,
):
    if prompt is None:
        prompt = torch.tensor([[3, 4]])
    settings = {
        "max_new_tokens": 4,
        "block_length": 4,
        "steps": 4,
    }
    settings.update(options)
    return sample(
        model,
        prompt,
        mask_token_id=MASK,
        config=SamplingConfig(family, **settings),
        seed=42,
        intervene=callback,
        bias_logits=bias,
    )


def test_llada1_fixed_schedule_and_prompt_are_immutable():
    model = FakeModel()
    prompt = torch.tensor([[3, 4]])
    original = prompt.clone()
    result = decode(model, prompt=prompt)
    assert torch.equal(prompt, original)
    assert all(torch.equal(row[:, :2], prompt) for row in model.inputs)
    assert result.token_ids == [1] * 4
    assert result.diagnostics["native_nfe"] == 4
    assert result.diagnostics["edited_tokens"] == 0
    assert [
        event["positions"] for event in result.diagnostics["update_events"]
    ] == [[3], [2], [1], [0]]
    assert all(options == {} for options in model.options)


def test_llada1_ragged_block_preserves_exact_budget():
    model = FakeModel()
    result = decode(
        model,
        max_new_tokens=7,
        block_length=3,
        steps=5,
    )
    assert result.token_ids == [1] * 7
    assert result.diagnostics["native_nfe"] == 5
    assert result.diagnostics["nfe_by_block"] == [2, 2, 1]
    assert result.diagnostics["committed_tokens"] == 7


@pytest.mark.parametrize("level", ["token", "commit", "block"])
def test_callback_timing_positions_and_native_ranking(level):
    model = FakeModel()
    calls = []

    def intervene(probabilities, positions, block, seed):
        calls.append((len(model.inputs), positions, block, seed))
        assert bool((probabilities[:, MASK] == 0).all())
        assert torch.allclose(
            probabilities.sum(-1),
            torch.ones(len(positions)),
        )
        # A replacement deliberately different from the native proposal.
        return [2] * len(positions), {
            "iterations": 3,
            "supports": [1, 2],
            "secret_phase": 17,
        }

    result = decode(model, steps=2, level=level, callback=intervene)
    assert result.token_ids == [2] * 4
    assert [
        event["positions"] for event in result.diagnostics["update_events"]
    ] == [[2, 3], [0, 1]]
    expected = {
        "token": [
            (1, [2], 0),
            (1, [3], 0),
            (2, [0], 0),
            (2, [1], 0),
        ],
        "commit": [(1, [2, 3], 0), (2, [0, 1], 0)],
        "block": [(2, [0, 1, 2, 3], 0)],
    }
    assert [call[:3] for call in calls] == expected[level]
    assert [call[3] for call in calls] == [
        event["draw_seed"] for event in result.diagnostics["fit_events"]
    ]
    assert len({call[3] for call in calls}) == len(calls)
    assert all(
        event["diagnostics"] == {"iterations": 3}
        for event in result.diagnostics["fit_events"]
    )


def test_block_marginals_come_from_first_commit():
    model = FakeModel(changing=True)
    received = []

    def intervene(probabilities, positions, block, seed):
        received.append(probabilities.clone())
        return [3] * len(positions), {}

    result = decode(model, steps=2, callback=intervene)
    assert received[0].argmax(-1).tolist() == [2, 2, 1, 1]
    assert result.token_ids == [3] * 4
    assert result.diagnostics["native_nfe"] == 2


def test_llada21_native_absolute_blocks_and_padding():
    model = FakeModel()
    prompt = torch.tensor([[3, 4, 3, 4, 3]])
    result = decode(
        model,
        "llada21",
        prompt=prompt,
        max_new_tokens=6,
        block_length=4,
        threshold=0.0,
        max_post_steps=0,
    )
    assert [row.shape[1] for row in model.inputs] == [8, 12]
    assert result.token_ids == [1] * 6
    assert result.diagnostics["committed_tokens"] == 6
    assert [
        event["positions"] for event in result.diagnostics["update_events"]
    ] == [
        [0, 1, 2],
        [3, 4, 5],
    ]
    for row, options in zip(model.inputs, model.options, strict=True):
        assert torch.equal(row[:, :5], prompt)
        mask = options["attention_mask"][0, 0]
        assert mask[0, 4] == 0
        assert mask[4, 0] == 1
        assert mask[4, 7] == 1
        assert options["position_ids"].tolist() == [
            list(range(row.shape[1])),
        ]
        assert options["use_cache"] is False


def test_llada21_threshold_fallback_and_steps_not_nfe_bound():
    model = FakeModel()
    result = decode(
        model,
        "llada21",
        threshold=1.0,
        editing_threshold=1.0,
        max_post_steps=0,
        steps=1,
    )
    # First block contains two generated tokens, second two plus padding.
    assert result.diagnostics["nfe_by_block"] == [2, 4]
    assert result.diagnostics["native_nfe"] == 6
    assert all(
        event["commits"] == 1 for event in result.diagnostics["update_events"]
    )
    assert MASK not in result.token_ids


@pytest.mark.parametrize("post_steps", [0, 1, 3])
def test_llada21_editing_bounds(post_steps):
    model = FakeModel(changing=True)
    result = decode(
        model,
        "llada21",
        prompt=torch.tensor([[3, 4, 3, 4]]),
        threshold=0.0,
        editing_threshold=0.0,
        max_post_steps=post_steps,
    )
    assert result.diagnostics["native_nfe"] == 1 + post_steps
    assert result.diagnostics["edited_tokens"] == 4 * post_steps
    assert result.token_ids == [1 + int(post_steps % 2 == 1)] * 4


def test_llada21_edits_during_unmasking_and_commit_callbacks():
    model = FakeModel(changing=True)
    calls = []

    def intervene(probabilities, positions, block, seed):
        calls.append(positions)
        return probabilities.argmax(-1).tolist(), {}

    result = decode(
        model,
        "llada21",
        prompt=torch.tensor([[3, 4, 3, 4]]),
        threshold=1.0,
        editing_threshold=0.0,
        max_post_steps=0,
        callback=intervene,
        level="commit",
    )
    assert calls == [[3], [2, 3], [1, 2, 3], [0, 1, 2, 3]]
    assert result.diagnostics["edited_tokens"] == 6
    assert result.diagnostics["committed_tokens"] == 4


@pytest.mark.parametrize("level", ["token", "commit", "block"])
def test_llada21_callback_excludes_prompt_padding(level):
    model = FakeModel()
    calls = []

    def intervene(probabilities, positions, block, seed):
        calls.append((len(model.inputs), positions, block))
        assert all(0 <= position < 3 for position in positions)
        return [2] * len(positions), {}

    decode(
        model,
        "llada21",
        callback=intervene,
        max_new_tokens=3,
        threshold=0.0,
        editing_threshold=1.0,
        level=level,
        max_post_steps=0,
    )
    expected = (
        [(1, [0], 0), (1, [1], 0), (2, [2], 1)]
        if level == "token"
        else [(1, [0, 1], 0), (2, [2], 1)]
    )
    assert calls == expected


@pytest.mark.parametrize("level", ["token", "commit", "block"])
def test_unaligned_llada21_public_geometry_matches_exact_fits(level):
    model = FakeModel()
    calls = []

    def intervene(probabilities, positions, block, seed):
        calls.append((block, positions))
        return [2] * len(positions), {}

    result = decode(
        model,
        "llada21",
        prompt=torch.tensor([[3, 4, 3, 4, 3]]),
        max_new_tokens=6,
        block_length=4,
        max_post_steps=0,
        threshold=0.0,
        level=level,
        callback=intervene,
    )
    geometry = [
        {"block_index": 1, "lo": 0, "hi": 3},
        {"block_index": 2, "lo": 3, "hi": 6},
    ]
    assert result.diagnostics["public_blocks"] == geometry
    expected = (
        [(1, [0]), (1, [1]), (1, [2]), (2, [3]), (2, [4]), (2, [5])]
        if level == "token"
        else [(1, [0, 1, 2]), (2, [3, 4, 5])]
    )
    assert calls == expected
    for fit in result.diagnostics["fit_events"]:
        bounds = next(
            item
            for item in geometry
            if item["block_index"] == fit["block_index"]
        )
        assert all(
            bounds["lo"] <= position < bounds["hi"]
            for position in fit["positions"]
        )
    assert [row.shape[1] for row in model.inputs] == [8, 12]
    assert result.token_ids == [2] * 6


def test_llada1_public_geometry_is_generated_aligned():
    result = decode(
        FakeModel(),
        max_new_tokens=7,
        block_length=3,
        steps=5,
    )
    assert result.diagnostics["public_blocks"] == [
        {"block_index": 0, "lo": 0, "hi": 3},
        {"block_index": 1, "lo": 3, "hi": 6},
        {"block_index": 2, "lo": 6, "hi": 7},
    ]


def test_llada21_deferred_cache_retains_first_update_despite_later_edits():
    model = FakeModel(changing=True)
    calls = []

    def intervene(probabilities, positions, block, seed):
        calls.append(
            (
                len(model.inputs),
                positions,
                probabilities.argmax(-1).tolist(),
            )
        )
        return [3] * len(positions), {}

    result = decode(
        model,
        "llada21",
        prompt=torch.tensor([[3, 4, 3, 4]]),
        threshold=1.0,
        editing_threshold=0.0,
        max_post_steps=0,
        callback=intervene,
        level="block",
    )
    assert calls == [(4, [0, 1, 2, 3], [2, 1, 2, 1])]
    assert result.diagnostics["edited_tokens"] == 6
    assert result.token_ids == [3] * 4


@pytest.mark.parametrize("family", ["llada1", "llada21"])
def test_logits_bias_before_selection(family):
    model = FakeModel()
    seen = []

    def bias(tokens, logits, start, end):
        seen.append((start, end))
        logits = logits.clone()
        logits[:, start:end, 3] = 10
        tokens.fill_(0)  # The bias callback cannot mutate the canvas.
        return logits

    result = decode(
        model,
        family,
        bias=bias,
        threshold=0.0,
        max_post_steps=0,
    )
    assert result.token_ids == [3] * 4
    assert seen
    assert all(row[0, :2].tolist() == [3, 4] for row in model.inputs)


@pytest.mark.parametrize("family", ["llada1", "llada21"])
def test_native_randomness_is_local_and_deterministic(family):
    state = torch.random.get_rng_state().clone()
    first = decode(FakeModel(), family, proposal_temperature=0.7)
    second = decode(FakeModel(), family, proposal_temperature=0.7)
    assert first == second
    assert torch.equal(state, torch.random.get_rng_state())


@pytest.mark.parametrize("family", ["llada1", "llada21"])
def test_mask_candidate_is_excluded_from_intervention_marginals(family):
    model = FakeModel(mask_dominant=True)

    def intervene(probabilities, positions, block, seed):
        assert bool((probabilities[:, MASK] == 0).all())
        assert torch.allclose(
            probabilities.sum(-1),
            torch.ones(len(positions)),
        )
        return [1] * len(positions), {}

    result = decode(
        model,
        family,
        callback=intervene,
        threshold=0.0,
        max_post_steps=0,
    )
    assert MASK not in result.token_ids


def test_categorical_callbacks_use_distinct_repeatable_draw_streams():
    class UniformModel:
        def __call__(self, tokens, **kwargs):
            return SimpleNamespace(logits=torch.zeros((*tokens.shape, 6)))

    marker = Marker(
        MarkingConfig(
            "clean",
            "token",
            "chain",
            42,
            TransportConfig(cap=0),
        ),
        tokenizer=list(range(6)),
        mask_token_id=MASK,
        device="cpu",
    )
    options = {
        "max_new_tokens": 12,
        "block_length": 4,
        "steps": 12,
        "level": "token",
        "callback": marker.intervene,
    }
    first = decode(UniformModel(), **options)
    second = decode(UniformModel(), **options)
    assert first == second
    seeds = [event["draw_seed"] for event in first.diagnostics["fit_events"]]
    assert len(set(seeds)) == 12
    assert len(set(first.token_ids)) > 1
    assert MASK not in first.token_ids


@pytest.mark.parametrize("family", ["llada1", "llada21"])
def test_padded_model_vocabulary_is_excluded_before_bias_and_sampling(family):
    class PaddedModel:
        def __call__(self, tokens, **kwargs):
            logits = torch.zeros((*tokens.shape, 10))
            logits[..., 9] = 100
            logits[..., 1] = 4
            return SimpleNamespace(logits=logits)

    seen = []

    def bias(tokens, logits, start, end):
        seen.append(logits.shape[-1])
        return logits

    result = decode(
        PaddedModel(),
        family,
        vocab_size=6,
        bias=bias,
        threshold=0.0,
        max_post_steps=0,
    )
    assert result.token_ids == [1] * 4
    assert all(width == 6 for width in seen)


@pytest.mark.parametrize("family", ["llada1", "llada21"])
def test_real_categorical_callback_cannot_sample_reserved_mask(family):
    marker = Marker(
        MarkingConfig("clean", "block", "chain", 42, TransportConfig(cap=0)),
        tokenizer=list(range(6)),
        mask_token_id=MASK,
        device="cpu",
    )
    result = decode(
        FakeModel(mask_dominant=True),
        family,
        callback=marker.intervene,
        vocab_size=6,
        threshold=0.0,
        max_post_steps=0,
    )
    assert MASK not in result.token_ids


def test_deferred_resampling_retains_old_context_not_recomputed_conditionals():
    class DependentModel:
        def __call__(self, tokens, **kwargs):
            logits = torch.full((*tokens.shape, 6), -torch.inf)
            logits[:, :1, 3] = 0
            logits[:, 1, 1:3] = torch.tensor([0.0, -1.0])
            if tokens[0, 1] == MASK:
                logits[:, 2, 3:5] = 0
            else:
                logits[:, 2, 3 if tokens[0, 1] == 1 else 4] = 0
            return SimpleNamespace(logits=logits)

    def force_alternative(probabilities, positions, block, seed):
        sampled = probabilities.argmax(-1).tolist()
        for index, position in enumerate(positions):
            if position == 0:
                sampled[index] = 2
        return sampled, {}

    settings = {
        "prompt": torch.tensor([[3]]),
        "max_new_tokens": 2,
        "block_length": 2,
        "steps": 2,
        "callback": force_alternative,
    }
    deferred = decode(DependentModel(), level="block", **settings)
    at_commit = decode(DependentModel(), level="token", **settings)
    assert deferred.token_ids == [2, 3]
    assert at_commit.token_ids == [2, 4]


def test_bias_and_sampling_callbacks_are_mutually_exclusive():
    with pytest.raises(ValueError, match="mutually exclusive"):
        decode(
            FakeModel(),
            bias=lambda tokens, logits, start, end: logits,
            callback=lambda probabilities, positions, block, seed: (
                [1] * len(positions),
                {},
            ),
        )


@pytest.mark.parametrize("token", [MASK, -1, 6])
def test_invalid_callback_tokens_fail_explicitly(token):
    def intervene(probabilities, positions, block, seed):
        return [token] * len(positions), {}

    with pytest.raises(ValueError, match="non-mask token"):
        decode(FakeModel(), callback=intervene)


@pytest.mark.parametrize(
    "settings",
    [
        {"steps": 0},
        {"steps": 5},
        {"block_length": 0},
        {"max_new_tokens": 0},
        {"input_temperature": 0.0},
        {"proposal_temperature": -1.0},
        {"threshold": float("nan")},
        {"editing_threshold": 1.1},
        {"max_post_steps": -1},
        {"level": "unknown"},
        {"vocab_size": 0},
        {"vocab_size": 5},
        {"max_new_tokens": 8, "steps": 1},
    ],
)
def test_config_does_not_silently_cap_or_downsize(settings):
    with pytest.raises(ValueError):
        decode(FakeModel(), **settings)


def test_loading_validation_without_fetching_models():
    assert set(MODEL_SPECS) == {"llada1", "llada21"}
    assert MODEL_SPECS["llada21"].mask_token_id == 156895
    with pytest.raises(ValueError, match="family"):
        load_model("unknown")
    with pytest.raises(ValueError, match="dtype"):
        load_model("llada1", device="cpu", dtype="unknown")
    if not torch.cuda.is_available():
        with pytest.raises(RuntimeError, match="CUDA"):
            load_model("llada21", device="cuda")


def test_modules_load_from_unrelated_cwd_without_production_dependencies():
    package = Path(__file__).resolve().parents[1] / "watermarking"
    code = (
        "import runpy, sys; "
        f"runpy.run_path({str(package / 'models.py')!r}); "
        f"runpy.run_path({str(package / 'sampler.py')!r}); "
        "assert 'transformers' not in sys.modules; "
        "assert not any(n == 'otwm' or n.startswith('otwm.') "
        "for n in sys.modules)"
    )
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parent,
        env=environment,
        check=True,
        capture_output=True,
        text=True,
    )


def test_eb_selection_matches_research_entropy_budget_rule():
    entropy = torch.tensor([0.125, 0.25, 0.5, 2.0], dtype=torch.float64)
    masked = torch.tensor([True, True, True, True])
    assert _eb_positions(entropy, masked, 0.375) == [0, 1, 2]
    assert _eb_positions(entropy, masked, 0.0) == [0]
    assert _eb_positions(entropy, masked, 10.0) == [0, 1, 2, 3]
    masked[0] = False
    assert _eb_positions(entropy, masked, 0.25) == [1, 2]


def test_eb_all_confident_tokens_commit_together_and_steps_are_not_reused():
    class CertainModel:
        def __call__(self, tokens, **kwargs):
            logits = torch.full((*tokens.shape, 6), -torch.inf)
            logits[..., 1] = 0
            return SimpleNamespace(logits=logits)

    result = decode(
        CertainModel(),
        sampler="eb",
        gamma_eb=1.0,
        max_new_tokens=7,
        block_length=4,
        steps=1,
    )
    assert result.token_ids == [1] * 7
    assert result.diagnostics["nfe_by_block"] == [1, 1]
    assert [
        event["commits"] for event in result.diagnostics["update_events"]
    ] == [
        4,
        3,
    ]
    assert "entropy-budget" in result.diagnostics["steps_semantics"]


def test_eb_zero_budget_still_makes_progress():
    result = decode(FakeModel(), sampler="eb", gamma_eb=0, steps=1)
    assert result.diagnostics["native_nfe"] == 4
    assert all(
        event["commits"] == 1 for event in result.diagnostics["update_events"]
    )


class OutOfOrderEOSModel:
    def __call__(self, tokens, **kwargs):
        logits = torch.zeros((*tokens.shape, 6))
        logits[..., 1] = 3
        logits[:, 3, 4] = 12
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("sampler", ["low_confidence", "eb"])
def test_eos_resolves_prefix_before_stopping_without_next_block(sampler):
    result = decode(
        OutOfOrderEOSModel(),
        prompt=torch.tensor([[3]]),
        max_new_tokens=8,
        block_length=4,
        steps=8,
        sampler=sampler,
        gamma_eb=0,
        eos_token_ids=(4,),
    )
    assert result.token_ids == [1, 1, 4]
    assert result.diagnostics["native_nfe"] == 3
    assert result.diagnostics["stop_reason"] == "eos"
    assert [
        len(event["positions"])
        for event in result.diagnostics["update_events"]
    ] == [1, 1, 1]
    assert result.diagnostics["public_blocks"][-1]["hi"] == 8


def test_fixed_length_opt_out_preserves_full_generation():
    result = decode(
        OutOfOrderEOSModel(),
        prompt=torch.tensor([[3]]),
        max_new_tokens=8,
        block_length=4,
        steps=8,
        eos_token_ids=(4,),
        early_stop=False,
    )
    assert len(result.token_ids) == 8
    assert result.diagnostics["native_nfe"] == 8
    assert result.diagnostics["stop_reason"] == "max_new_tokens"


def test_deferred_eos_waits_for_full_block_and_final_coupling():
    calls = []

    def intervene(probabilities, positions, block, seed):
        calls.append(positions)
        return [1, 1, 4, 1], {}

    result = decode(
        OutOfOrderEOSModel(),
        prompt=torch.tensor([[3]]),
        max_new_tokens=8,
        block_length=4,
        steps=8,
        eos_token_ids=(4,),
        level="block",
        callback=intervene,
    )
    assert result.token_ids == [1, 1, 4]
    assert result.diagnostics["native_nfe"] == 4
    assert calls == [[0, 1, 2, 3]]
    events = result.diagnostics["token_events"]
    assert events[0]["phase"] == "native_provisional"
    assert events[-2]["phase"] == "block_ready"
    assert events[-1]["phase"] == "finished"


def test_llada21_eos_waits_for_full_canvas_and_stability():
    class ChangingEOSModel:
        def __init__(self):
            self.calls = 0

        def __call__(self, tokens, **kwargs):
            self.calls += 1
            logits = torch.zeros((*tokens.shape, 6))
            logits[..., 1 if self.calls == 1 else 2] = 8
            logits[:, 6, 4] = 12
            return SimpleNamespace(logits=logits)

    model = ChangingEOSModel()
    result = decode(
        model,
        "llada21",
        prompt=torch.tensor([[3, 3, 3, 3]]),
        max_new_tokens=8,
        eos_token_ids=(4,),
        threshold=0.0,
        editing_threshold=0.0,
        max_post_steps=3,
    )
    assert result.token_ids == [2, 2, 4]
    assert model.calls == 3
    assert result.diagnostics["canvas_stable_by_block"] == [True]
    assert result.diagnostics["stop_reason"] == "eos"


def test_llada21_unstable_eos_is_not_reported_as_complete():
    with pytest.raises(RuntimeError, match="did not stabilize"):
        decode(
            OutOfOrderEOSModel(),
            "llada21",
            eos_token_ids=(4,),
            threshold=0.0,
            max_post_steps=0,
        )


def test_streamed_token_events_match_saved_updates_and_final_result():
    observed = []
    model = FakeModel()
    result = sample(
        model,
        torch.tensor([[3, 4]]),
        mask_token_id=MASK,
        config=SamplingConfig(
            "llada1",
            max_new_tokens=4,
            block_length=4,
            steps=4,
        ),
        seed=42,
        on_event=lambda event: observed.append(
            (len(model.inputs), event.copy())
        ),
    )
    events = result.diagnostics["token_events"]
    assert [event for _, event in observed] == events
    assert [nfe for nfe, _ in observed] == [1, 2, 3, 4, 4]
    canvas = [MASK] * 4
    for event in events:
        for position, token in zip(
            event["positions"],
            event["token_ids"],
            strict=True,
        ):
            canvas[position] = token
    assert canvas == result.token_ids
