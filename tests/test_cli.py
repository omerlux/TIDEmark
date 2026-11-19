"""Offline command integration, not a substitute for real-model validation."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from watermarking import cli
from watermarking.baselines import (
    Marker,
    MarkingConfig,
    keyed_uniforms,
    load_wmdlm,
    retained_probabilities,
)
from watermarking.detection import score_record
from watermarking.evaluation import auc, evaluate, threshold
from watermarking.io import read_jsonl
from watermarking.transport import TransportConfig


class FixtureTokenizer:
    eos_token_id = 6

    def __len__(self) -> int:
        return 8

    def __call__(self, text: str, **kwargs: object) -> dict:
        return {"input_ids": torch.tensor([[1, 3]])}

    def apply_chat_template(self, messages: list, **kwargs: object) -> str:
        return messages[0]["content"]

    def decode(self, tokens: list[int], **kwargs: object) -> str:
        return " ".join(map(str, tokens))


class FixtureModel:
    device = torch.device("cpu")

    def __call__(self, input_ids: torch.Tensor, **kwargs: object) -> object:
        logits = torch.zeros((*input_ids.shape, 8), dtype=torch.float32)
        logits[..., 2] = 3.0
        logits[..., 7] = -10.0
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("method_name", ["tidemark", "gmot"])
def test_generate_detect_evaluate_without_production(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    method_name: str,
) -> None:
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *args, **kwargs: (
            FixtureModel(),
            FixtureTokenizer(),
            SimpleNamespace(
                mask_token_id=7,
                model_id="offline-fixture",
                revision="v1",
            ),
        ),
    )
    paths = {}
    for role, method in (
        ("positive", method_name),
        ("clean", "clean"),
        ("calibration", "clean"),
    ):
        prompts = tmp_path / f"{role}.prompts.jsonl"
        prompts.write_text(
            "".join(
                json.dumps({"id": f"{role}-{i}", "prompt": f"example {i}"})
                + "\n"
                for i in range(3)
            ),
        )
        generated = tmp_path / f"{role}.jsonl"
        cli.generate_main(
            [
                "--inputs",
                str(prompts),
                "--output",
                str(generated),
                "--method",
                method,
                "--device",
                "cpu",
                "--states",
                "4",
                "--max-new-tokens",
                "4",
                "--block-length",
                "2",
                "--steps",
                "4",
                "--cap",
                "4",
                "--epsilon",
                "0.5",
                "--max-iterations",
                "500",
            ]
        )
        rows = list(read_jsonl(generated))
        assert len(rows) == 3
        assert all(len(row["token_ids"]) == 4 for row in rows)
        assert all(7 not in row["token_ids"] for row in rows)
        assert all("key" not in row["recipe"] for row in rows)
        if role == "positive":
            assert all(row["recipe"]["method"] == "tidemark" for row in rows)
            if method_name == "gmot":
                for row in rows:
                    row["recipe"]["method"] = "gmot"
                generated.write_text(
                    "".join(json.dumps(row) + "\n" for row in rows)
                )
        detected = tmp_path / f"{role}.scored.jsonl"
        cli.detect_main(
            [
                "--inputs",
                str(generated),
                "--output",
                str(detected),
                "--method",
                method_name,
                "--key-null-trials",
                "3",
            ]
        )
        assert all(
            row["detection"]["method"] == "tidemark"
            for row in read_jsonl(detected)
        )
        paths[role] = detected
    report = tmp_path / "evaluation.results.json"
    cli.evaluate_main(
        [
            "--positive",
            str(paths["positive"]),
            "--clean",
            str(paths["clean"]),
            "--calibration",
            str(paths["calibration"]),
            "--output",
            str(report),
            "--bootstrap",
            "10",
        ]
    )
    result = json.loads(report.read_text())
    assert result["counts"] == {
        "positive": 3,
        "clean_test": 3,
        "clean_calibration": 3,
    }
    assert all(
        len(metric["ci95"]) == 2 for metric in result["metrics"].values()
    )
    with pytest.raises(SystemExit):
        cli.detect_main(
            [
                "--inputs",
                str(paths["positive"]),
                "--output",
                str(report),
            ]
        )


def test_sparse_pcg_replay_and_nucleus_boundary() -> None:
    seed = abs(15485863 * 4 + 32452867 * 42) % (2**63 - 1)
    expected = np.random.default_rng(seed).random(20)
    ids = [12, 0, 12, 19]
    np.testing.assert_array_equal(
        keyed_uniforms(3, 42, ids),
        expected[ids],
    )
    probabilities = torch.tensor([[0.5, 0.3, 0.2, 0.0]])
    supported = retained_probabilities(
        probabilities,
        top_p=0.7,
        cap=0,
    )
    indices = torch.nonzero(supported[0] > 0, as_tuple=True)[0]
    assert indices.tolist() == [0, 1]
    assert float(probabilities[0, indices].sum()) == pytest.approx(0.8)


def test_no_signal_and_unsupported_combinations_are_errors() -> None:
    with pytest.raises(ValueError, match="singleton"):
        MarkingConfig("tidemark", "token", "chain", 42, TransportConfig())
    with pytest.raises(ValueError, match="requires"):
        MarkingConfig("dmark", "token", "chain", 42, TransportConfig())
    with pytest.raises(ValueError, match="fixed key"):
        MarkingConfig("wmdlm", "token", "chain", 99, TransportConfig())
    record = {
        "schema_version": 1,
        "id": 0,
        "token_ids": [2],
        "prompt_token_ids": [],
        "public_blocks": [{"block_index": 0, "lo": 0, "hi": 2}],
        "recipe": {
            "method": "tidemark",
            "block_length": 2,
            "states": 4,
            "level": "block",
            "topology": "chain",
            "max_new_tokens": 2,
        },
    }
    with pytest.raises(ValueError, match="no observable"):
        score_record(record, key=42)


def test_llada21_public_geometry_and_truncation() -> None:
    from watermarking.scores import pair_reward, side_state

    record = {
        "schema_version": 1,
        "id": 0,
        "token_ids": [1, 2, 3, 4],
        "prompt_token_ids": [1] * 5,
        "public_blocks": [
            {"block_index": 1, "lo": 0, "hi": 3},
            {"block_index": 2, "lo": 3, "hi": 6},
        ],
        "recipe": {
            "method": "tidemark",
            "family": "llada21",
            "block_length": 4,
            "states": 4,
            "level": "block",
            "topology": "chain",
            "max_new_tokens": 6,
        },
    }
    state = side_state(1, 42, 4)
    expected = (
        pair_reward(1, 2, state, 4) + pair_reward(2, 3, state, 4)
    ) / np.sqrt(2)
    result = score_record(record, key=42)
    assert result["terms"] == 2
    assert result["score"] == pytest.approx(expected)
    record["public_blocks"][1]["lo"] = 2
    with pytest.raises(ValueError, match="public blocks"):
        score_record(record, key=42)


def test_dilated_public_detector_reproduces_prompt_and_cross_block() -> None:
    from watermarking.scores import dilated_state, pair_reward

    record = {
        "schema_version": 1,
        "id": "dilation-reference",
        "token_ids": list(range(10, 19)),
        "prompt_token_ids": list(range(20, 27)),
        "public_blocks": [
            {"block_index": 3, "lo": 0, "hi": 4},
            {"block_index": 4, "lo": 4, "hi": 8},
            {"block_index": 5, "lo": 8, "hi": 12},
        ],
        "recipe": {
            "method": "tidemark",
            "block_length": 4,
            "states": 3,
            "level": "commit",
            "topology": "dilated",
            "max_new_tokens": 12,
            "dilation_stride": 5,
            "public_position_origin": "generated_token_0",
        },
    }
    expected = []
    for right in range(9):
        left = right - 5
        parent = (
            record["prompt_token_ids"][7 + left]
            if left < 0
            else record["token_ids"][left]
        )
        block = 3 + right // 4
        expected.append(
            pair_reward(
                record["token_ids"][right],
                parent,
                dilated_state(block, right % 5, 42, 3),
                3,
            )
        )
    readout = score_record(record, key=42)
    assert readout["terms"] == 9
    assert readout["score"] == pytest.approx(sum(expected) / np.sqrt(9))
    assert readout == score_record(json.loads(json.dumps(record)), key=42)
    assert not any(
        name in json.dumps(readout) for name in ("key", "state", "support")
    )
    record["token_ids"] = record["token_ids"][:3]
    partial = score_record(record, key=42)
    assert partial["terms"] == 3
    record["prompt_token_ids"][0] = 99
    assert score_record(record, key=42) == partial
    record["prompt_token_ids"] = []
    with pytest.raises(ValueError, match="no observable"):
        score_record(record, key=42)
    del record["recipe"]["public_position_origin"]
    with pytest.raises(ValueError, match="origin"):
        score_record(record, key=42)


def test_dilated_generation_cli_records_explicit_topology_and_stride() -> None:
    args = cli.generation_parser().parse_args(
        [
            "--topology",
            "dilated",
            "--prompt",
            "example",
            "--output",
            "out.jsonl",
        ]
    )
    assert args.topology == "dilated"
    assert args.dilation_stride == 5


@pytest.mark.parametrize("family", ["llada1", "llada21"])
@pytest.mark.parametrize("level", ["block", "commit"])
def test_dilated_real_backend_cli_generation_detection_and_trace(
    family: str,
    level: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *args, **kwargs: (
            FixtureModel(),
            FixtureTokenizer(),
            SimpleNamespace(
                mask_token_id=7,
                model_id="offline-fixture",
                revision="v1",
            ),
        ),
    )
    output = tmp_path / "generated.jsonl"
    detected = tmp_path / "scored.jsonl"
    cli.generate_main(
        [
            "--model-family",
            family,
            "--method",
            "tidemark",
            "--topology",
            "dilated",
            "--level",
            level,
            "--prompt",
            "fixture",
            "--output",
            str(output),
            "--device",
            "cpu",
            "--max-new-tokens",
            "8",
            "--block-length",
            "4",
            "--steps",
            "4",
            "--states",
            "2",
            "--cap",
            "2",
            "--epsilon",
            "0.7",
            "--max-iterations",
            "500",
            "--no-early-stop",
            "--threshold",
            "0",
            "--max-post-steps",
            "1",
        ]
    )
    row = list(read_jsonl(output))[0]
    assert len(row["token_ids"]) == 8
    assert row["recipe"]["topology"] == "dilated"
    assert row["recipe"]["dilation_stride"] == 5
    assert row["recipe"]["public_position_origin"] == "generated_token_0"
    assert row["diagnostics"]["fit_events"]
    assert 7 not in row["token_ids"]
    cli.detect_main(["--inputs", str(output), "--output", str(detected)])
    result = list(read_jsonl(detected))[0]
    assert result["detection"]["terms"] == 5
    assert all(
        not {"states", "key", "support_token_ids"}.intersection(
            event["diagnostics"]
        )
        for event in row["diagnostics"]["fit_events"]
    )
    assert (
        row["diagnostics"]["token_events"][-1]["token_ids"] == row["token_ids"]
    )


def test_dilated_text_only_detector_requires_original_public_prompt(
    tmp_path: Path,
) -> None:
    with pytest.raises(SystemExit):
        cli.detect_main(
            [
                "--text",
                "received",
                "--topology",
                "dilated",
                "--output",
                str(tmp_path / "score.jsonl"),
            ]
        )


def test_tied_auc_and_strict_calibration_threshold() -> None:
    positive = np.asarray([0.0, 1.0, 2.0])
    negative = np.asarray([0.0, 1.0])
    assert auc(positive, negative) == pytest.approx(2 / 3)
    scores = np.asarray([0.0, 1.0, 1.0, 2.0])
    cutoff = threshold(scores, 0.25)
    assert np.mean(scores > cutoff) <= 0.25


def test_reusing_calibration_rows_is_rejected() -> None:
    row = {"id": 1}
    with pytest.raises(ValueError, match="disjoint"):
        evaluate([row], [row], [row], bootstrap=2)


@pytest.mark.parametrize("method", ["wmdlm", "dmark"])
def test_upstream_default_level_is_resolved_without_overriding_explicit_flags(
    method: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured = []

    class ReachedMarker(Exception):
        pass

    def marker(config, **kwargs):
        captured.append(config)
        raise ReachedMarker

    monkeypatch.setattr(cli, "Marker", marker)
    monkeypatch.setattr(cli, "validate_baseline_dependencies", lambda _: None)
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *args, **kwargs: (
            FixtureModel(),
            FixtureTokenizer(),
            SimpleNamespace(mask_token_id=7),
        ),
    )
    arguments = [
        "--method",
        method,
        "--prompt",
        "example",
        "--output",
        str(tmp_path / "output.jsonl"),
    ]
    if method == "dmark":
        arguments += ["--dmark-bitmap", str(tmp_path / "bitmap.bin")]
    with pytest.raises(ReachedMarker):
        cli.generate_main(arguments)
    assert captured[0].level == "token"
    assert captured[0].gamma == (0.25 if method == "wmdlm" else 0.5)
    with pytest.raises(SystemExit):
        cli.generate_main(arguments + ["--level", "block"])
    assert len(captured) == 1


@pytest.mark.parametrize(
    "arguments",
    [
        ["--method", "dmark"],
        ["--method", "tidemark", "--level", "commit"],
        ["--method", "tidemark", "--block-length", "1"],
    ],
)
def test_impossible_configurations_fail_before_loading_weights(
    arguments: list[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unexpected_load(*args, **kwargs):
        raise AssertionError("weights must not be loaded for invalid options")

    monkeypatch.setattr(cli, "load_model", unexpected_load)
    with pytest.raises(SystemExit):
        cli.generate_main(
            arguments
            + [
                "--prompt",
                "example",
                "--output",
                str(tmp_path / "output.jsonl"),
            ]
        )
    assert not (tmp_path / "output.jsonl").exists()


def test_missing_upstream_dependency_fails_before_loading_weights(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from watermarking import baselines

    monkeypatch.setattr(baselines, "find_spec", lambda _: None)

    def unexpected_load(*args, **kwargs):
        raise AssertionError("weights must not be loaded for missing packages")

    monkeypatch.setattr(cli, "load_model", unexpected_load)
    with pytest.raises(SystemExit):
        cli.generate_main(
            [
                "--method",
                "wmdlm",
                "--prompt",
                "example",
                "--output",
                str(tmp_path / "output.jsonl"),
            ]
        )
    assert not (tmp_path / "output.jsonl").exists()


def test_eb_cli_streams_token_updates_and_records_default_eos_policy(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *args, **kwargs: (
            FixtureModel(),
            FixtureTokenizer(),
            SimpleNamespace(
                mask_token_id=7,
                model_id="offline-fixture",
                revision="v1",
            ),
        ),
    )
    generated = tmp_path / "generated.jsonl"
    trace_path = tmp_path / "trace.jsonl"
    cli.generate_main(
        [
            "--method",
            "native_clean",
            "--sampler",
            "eb",
            "--prompt",
            "example",
            "--device",
            "cpu",
            "--max-new-tokens",
            "4",
            "--block-length",
            "4",
            "--steps",
            "1",
            "--output",
            str(generated),
            "--trace-output",
            str(trace_path),
        ]
    )
    row = list(read_jsonl(generated))[0]
    assert row["recipe"]["sampler"] == "eb"
    assert row["recipe"]["gamma_eb"] == 1.0
    assert row["recipe"]["early_stop"] is True
    assert row["recipe"]["eos_token_ids"] == [6]
    trace = list(read_jsonl(trace_path))
    assert [record["event"] for record in trace] == (
        row["diagnostics"]["token_events"]
    )
    assert trace[-1]["event"]["phase"] == "finished"
    assert all(
        len(record["event"]["token_texts"])
        == len(record["event"]["token_ids"])
        for record in trace
    )


@pytest.mark.parametrize("predicted", [False, True])
def test_dmark_neighbor_bias_uses_upstream_bitmap(
    predicted: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from watermarking import baselines

    matrix = torch.zeros(8, 8, dtype=torch.bool)
    matrix[1, 2] = True
    matrix[2, 3] = True
    bitmap = SimpleNamespace(
        get_row=lambda token: matrix[token],
        get_col=lambda token: matrix[:, token],
    )
    monkeypatch.setattr(
        baselines,
        "load_dmark",
        lambda *args: SimpleNamespace(bitmap=bitmap),
    )
    config = MarkingConfig(
        "dmark",
        "token",
        "chain",
        42,
        TransportConfig(),
        dmark_bitmap="fixture",
        dmark_strategy=(
            "predict-bidirectional" if predicted else "bidirectional"
        ),
    )
    marker = Marker(
        config,
        tokenizer=FixtureTokenizer(),
        mask_token_id=7,
        device="cpu",
    )
    tokens = torch.tensor([[1, 7, 7]])
    logits = torch.zeros(1, 3, 8)
    logits[0, 2, 3] = 1
    result = marker.bias_logits(tokens, logits, 1, 2)
    assert result[0, 1, 2] == (4 if predicted else 2)
    assert torch.equal(result[0, 0], logits[0, 0])
    assert torch.equal(tokens, torch.tensor([[1, 7, 7]]))


def test_optional_wmdlm_real_package_cpu_interface() -> None:
    pytest.importorskip("dlm_watermark")

    class Tokenizer:
        def get_vocab(self) -> dict[str, int]:
            return {str(index): index for index in range(64)}

    processor = load_wmdlm(Tokenizer(), "cpu", 0.5)
    processor.set_mask_token(63)
    logits = torch.randn(
        1,
        4,
        64,
        generator=torch.Generator().manual_seed(42),
    )
    original = logits.clone()
    boosted, _ = processor.watermark_logits(
        torch.tensor([[1, 63, 63, 2]]),
        logits,
    )
    assert boosted.shape == original.shape
    assert torch.isfinite(boosted).all()
    record = {
        "schema_version": 1,
        "id": 0,
        "token_ids": [1, 2, 3, 4],
        "prompt_token_ids": [],
        "public_blocks": [{"block_index": 0, "lo": 0, "hi": 4}],
        "recipe": {
            "method": "wmdlm",
            "level": "token",
            "topology": "chain",
            "block_length": 4,
            "states": 4,
            "max_new_tokens": 4,
            "context_temperature": 0.5,
        },
    }
    result = score_record(
        record,
        key=42,
        tokenizer=Tokenizer(),
        upstream=processor,
    )
    assert result["score"] == pytest.approx(-np.log(0.578125))


def test_matched_prompt_bootstrap_aligns_ids_and_is_deterministic() -> None:
    recipe = {
        "family": "llada1",
        "level": "block",
        "topology": "chain",
        "block_length": 4,
        "states": 4,
    }

    def rows(prefix: str, values: list[float]) -> list[dict]:
        return [
            {
                "id": f"{prefix}{index}",
                "recipe": recipe,
                "seed": 42,
                "detection": {
                    "method": "tidemark",
                    "score_units": "fixture",
                    "score": score,
                },
            }
            for index, score in enumerate(values)
        ]

    positive = rows("test", [2.0, 3.0, 4.0])
    clean = rows("test", [0.0, 1.0, 2.0])
    calibration = rows("cal", [0.0, 0.5, 1.0])
    first = evaluate(positive, clean, calibration, bootstrap=10, seed=42)
    positive[0]["detection"]["method"] = "gmot"
    second = evaluate(
        positive,
        list(reversed(clean)),
        calibration,
        bootstrap=10,
        seed=42,
    )
    assert first == second
    assert first["uncertainty"] == (
        "paired prompt bootstrap, calibration refitted"
    )


@pytest.mark.parametrize("population", ["positive", "clean", "calibration"])
@pytest.mark.parametrize(
    "family,sampler,field,value,rejected",
    [
        ("llada1", "low_confidence", "max_new_tokens", 128, True),
        ("llada1", "eb", "max_new_tokens", 128, True),
        ("llada21", "low_confidence", "max_new_tokens", 128, True),
        ("llada1", "low_confidence", "steps", 64, True),
        ("llada1", "eb", "steps", 64, False),
        ("llada21", "low_confidence", "steps", 64, False),
        ("llada21", "low_confidence", "threshold", 0.9, True),
        ("llada21", "low_confidence", "editing_threshold", 0.9, True),
        ("llada21", "low_confidence", "max_post_steps", 0, True),
        ("llada1", "low_confidence", "threshold", 0.9, False),
        ("llada1", "low_confidence", "editing_threshold", 0.9, False),
        ("llada1", "low_confidence", "max_post_steps", 0, False),
    ],
)
def test_evaluation_schedule_compatibility(
    population: str,
    family: str,
    sampler: str,
    field: str,
    value: int | float,
    rejected: bool,
) -> None:
    recipe = {
        "family": family,
        "sampler": sampler,
        "level": "block",
        "topology": "chain",
        "block_length": 4,
        "states": 4,
        "max_new_tokens": 256,
        "steps": 128,
        "threshold": 0.7,
        "editing_threshold": 0.5,
        "max_post_steps": 16,
    }
    populations = {
        name: [
            {
                "id": "cal0" if name == "calibration" else "test0",
                "recipe": dict(recipe),
                "detection": {
                    "method": "tidemark",
                    "score_units": "fixture",
                    "score": score,
                },
            }
        ]
        for name, score in (
            ("positive", 3.0),
            ("clean", 1.0),
            ("calibration", 0.0),
        )
    }
    matched = evaluate(**populations, bootstrap=2, seed=42)
    populations[population][0]["recipe"][field] = value
    if rejected:
        with pytest.raises(ValueError, match="matching model/input recipes"):
            evaluate(**populations, bootstrap=2, seed=42)
    else:
        assert evaluate(**populations, bootstrap=2, seed=42) == matched
