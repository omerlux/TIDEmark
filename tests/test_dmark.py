"""CPU-only packed-artifact tests; synthetic bits do not certify CUDA RNG."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from watermarking.baselines import (
    Marker,
    MarkingConfig,
    load_dmark,
    validate_baseline_dependencies,
)
from watermarking.detection import score_record
from watermarking.dmark import DMarkBitmapArtifact, DMarkWatermark
from watermarking.transport import TransportConfig


class TinyTokenizer:
    def __init__(self, vocab_size: int = 16) -> None:
        self.vocab_size = vocab_size

    def __len__(self) -> int:
        return self.vocab_size


def write_artifact(directory: Path, matrix: np.ndarray) -> Path:
    directory.mkdir()
    metadata = {}
    for order, filename, values in (
        ("row_major", "bitmap_row.bin", matrix),
        ("col_major", "bitmap_col.bin", matrix.T),
    ):
        packed = np.packbits(values, axis=1, bitorder="big").tobytes()
        (directory / filename).write_bytes(packed)
        metadata[order] = {
            "vocab_size": len(matrix),
            "ratio": 0.5,
            "key": 42,
            "packing_order": order,
            "upstream_revision": "synthetic-cpu-fixture",
            "checksum_sha256": hashlib.sha256(packed).hexdigest(),
        }
    (directory / "metadata.json").write_text(json.dumps(metadata))
    return directory


@pytest.fixture
def artifact(tmp_path: Path) -> tuple[Path, np.ndarray]:
    matrix = np.random.default_rng(42).integers(
        0, 2, size=(16, 16), dtype=np.uint8
    )
    return write_artifact(tmp_path / "bitmap", matrix), matrix


def config(directory: Path, strategy: str = "bidirectional") -> MarkingConfig:
    return MarkingConfig(
        "dmark",
        "token",
        "chain",
        42,
        TransportConfig(),
        dmark_bitmap=str(directory),
        dmark_strategy=strategy,
    )


def record(tokens: list[int], prompt: list[int], strategy: str) -> dict:
    return {
        "schema_version": 1,
        "id": "tiny-dmark",
        "token_ids": tokens,
        "prompt_token_ids": prompt,
        "recipe": {
            "method": "dmark",
            "level": "token",
            "topology": "chain",
            "gamma": 0.5,
            "delta": 2.0,
            "dmark_strategy": strategy,
            "block_length": len(tokens),
            "max_new_tokens": len(tokens),
            "states": 2,
        },
        "public_blocks": [{"block_index": 0, "lo": 0, "hi": len(tokens)}],
    }


def binding(loaded: DMarkWatermark) -> dict:
    return {
        "vocab_size": loaded.bitmap.vocab_size,
        "eligible_vocab_size": loaded.effective_vocab_size,
        "row_sha256": loaded.bitmap.meta_row.checksum_sha256,
        "column_sha256": loaded.bitmap.meta_col.checksum_sha256,
        "upstream_revision": loaded.bitmap.meta_row.upstream_revision,
        "index_policy": "identity_prefix_no_remapping",
    }


def test_packed_rows_columns_and_no_external_dependency(
    artifact: tuple[Path, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory, matrix = artifact
    monkeypatch.setattr("watermarking.baselines.find_spec", lambda _: None)
    marking = config(directory)
    validate_baseline_dependencies(marking)
    loaded = load_dmark(marking, 16)
    assert loaded.config is marking
    assert isinstance(loaded.bitmap._rows, np.memmap)
    assert isinstance(loaded.bitmap._cols, np.memmap)
    for token in range(16):
        np.testing.assert_array_equal(
            loaded.bitmap.get_row(token).numpy(), matrix[token]
        )
        np.testing.assert_array_equal(
            loaded.bitmap.get_col(token).numpy(), matrix[:, token]
        )
    loaded.bitmap.close()


def test_preflight_reads_metadata_without_hashing_or_mapping(
    artifact: tuple[Path, np.ndarray],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    directory, _ = artifact

    def unexpected_scan(*args: object, **kwargs: object) -> None:
        pytest.fail("metadata preflight must not scan or map bitmap files")

    monkeypatch.setattr("watermarking.dmark._sha256_file", unexpected_scan)
    monkeypatch.setattr("watermarking.dmark.np.memmap", unexpected_scan)
    validate_baseline_dependencies(config(directory))


@pytest.mark.parametrize(
    ("changes", "message"),
    [({"key": 9}, "key mismatch"), ({"gamma": 0.25}, "gamma mismatch")],
)
def test_preflight_rejects_configuration_mismatch(
    artifact: tuple[Path, np.ndarray], changes: dict, message: str
) -> None:
    directory, _ = artifact
    with pytest.raises(ValueError, match=message):
        validate_baseline_dependencies(replace(config(directory), **changes))


def test_preflight_rejects_inconsistent_metadata(
    artifact: tuple[Path, np.ndarray],
) -> None:
    directory, _ = artifact
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["col_major"]["key"] = 9
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="row/column metadata disagree"):
        validate_baseline_dependencies(config(directory))


@pytest.mark.parametrize(
    "strategy", ["bidirectional", "predict-bidirectional"]
)
def test_loader_bias_detector_end_to_end(
    artifact: tuple[Path, np.ndarray], strategy: str
) -> None:
    directory, matrix = artifact
    marker = Marker(
        config(directory, strategy),
        tokenizer=TinyTokenizer(),
        mask_token_id=15,
        device="cpu",
    )
    tokens = torch.tensor([[5, 15, 15, 15]])
    generator = torch.Generator().manual_seed(7)
    logits = torch.randn(1, 4, 16, generator=generator, dtype=torch.float64)
    logits[..., 15] = -100
    original_logits = logits.clone()
    for position in (2, 1, 3):
        original_tokens = tokens.clone()
        expected = logits.clone()
        for neighbor, left in ((position - 1, True), (position + 1, False)):
            if not 0 <= neighbor < tokens.shape[1]:
                continue
            token = int(tokens[0, neighbor])
            if token == 15:
                if strategy == "bidirectional":
                    continue
                token = int(logits[0, neighbor].argmax())
            vector = matrix[token] if left else matrix[:, token]
            expected[0, position] += 2 * torch.tensor(vector).double()
        actual = marker.bias_logits(tokens, logits, position, position + 1)
        torch.testing.assert_close(actual, expected)
        assert actual.dtype == logits.dtype
        assert torch.equal(logits, original_logits)
        assert torch.equal(tokens, original_tokens)
        tokens[0, position] = actual[0, position].argmax()
    generated = tokens[0, 1:].tolist()
    result = score_record(
        record(generated, [5], strategy),
        key=42,
        tokenizer=TinyTokenizer(),
        dmark_bitmap=str(directory),
        upstream=marker.upstream,
    )
    left = [5, *generated[:-1]]
    hits = [bool(matrix[a, b]) for a, b in zip(left, generated, strict=True)]
    assert result["left_hits"] == hits
    assert result["green_count"] == sum(hits)
    assert result["terms"] == 3
    assert result["score"] == pytest.approx(
        (sum(hits) - 1.5) / math.sqrt(0.75)
    )
    assert result["right_hits_diagnostic"] == hits[1:] + [False]
    assert result["score_units"] == "native_left_z"
    assert result["native_p_value"] is None
    assert "not_empirically_validated" in result["calibration"]
    marker.upstream.bitmap.close()


@pytest.mark.parametrize("prompt", [[], [3]])
def test_native_repeated_pairs_are_not_deduplicated(
    artifact: tuple[Path, np.ndarray], prompt: list[int]
) -> None:
    directory, matrix = artifact
    tokens = [3, 3, 3, 3]
    result = score_record(
        record(tokens, prompt, "bidirectional"),
        key=42,
        tokenizer=TinyTokenizer(),
        dmark_bitmap=str(directory),
    )
    trials = 4 if prompt else 3
    hit = bool(matrix[3, 3])
    assert result["terms"] == trials
    assert result["green_count"] == trials * hit
    assert result["left_hits"] == ([hit] if prompt else [False]) + [hit] * 3
    assert result["score"] == pytest.approx(
        (trials * hit - trials * 0.5) / math.sqrt(trials * 0.25)
    )
    assert result["repetition_policy"] == "count_all_occurrences"
    assert result["artifact_binding"] == "legacy_unbound"


@pytest.mark.parametrize(
    "strategy", ["bidirectional", "predict-bidirectional"]
)
def test_padded_bitmap_preserves_original_ids(
    artifact: tuple[Path, np.ndarray], strategy: str
) -> None:
    directory, matrix = artifact
    tokenizer = TinyTokenizer(13)
    marker = Marker(
        config(directory, strategy),
        tokenizer=tokenizer,
        mask_token_id=12,
        device="cpu",
    )
    loaded = marker.upstream
    assert loaded.bitmap.vocab_size == 16
    assert loaded.effective_vocab_size == 13
    assert loaded.bitmap.meta_row.key == 42
    assert loaded.bitmap.meta_row.ratio == 0.5
    assert loaded.bitmap.get_row(2).shape == (16,)
    tokens = torch.tensor([[2, 12, 12]])
    logits = torch.zeros(1, 3, 13)
    logits[0, 2, 4] = 1
    expected = logits.clone()
    expected[0, 1] += 2 * torch.tensor(matrix[2, :13]).float()
    if strategy == "predict-bidirectional":
        expected[0, 1] += 2 * torch.tensor(matrix[:13, 4]).float()
    actual = marker.bias_logits(tokens, logits, 1, 2)
    torch.testing.assert_close(actual, expected)
    result = score_record(
        record([3, 4], [2], strategy),
        key=42,
        tokenizer=tokenizer,
        dmark_bitmap=str(directory),
        upstream=loaded,
    )
    hits = [bool(matrix[2, 3]), bool(matrix[3, 4])]
    assert result["left_hits"] == hits
    assert result["right_hits_diagnostic"] == [hits[1], False]
    assert result["score"] == pytest.approx((sum(hits) - 1) / math.sqrt(0.5))
    np.testing.assert_array_equal(loaded.bitmap.get_row(2), matrix[2])
    loaded.bitmap.close()


def test_bound_padded_artifact_readout(
    artifact: tuple[Path, np.ndarray],
) -> None:
    directory, _ = artifact
    loaded = load_dmark(config(directory), 13)
    observed = record([3, 4], [2], "bidirectional")
    observed["recipe"]["dmark_artifact"] = binding(loaded)
    result = score_record(
        observed,
        key=42,
        tokenizer=TinyTokenizer(13),
        upstream=loaded,
        dmark_bitmap=str(directory),
    )
    assert result["artifact_binding"] == "matched_record_receipt"
    loaded.bitmap.close()


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("vocab_size", 24),
        ("eligible_vocab_size", 16),
        ("row_sha256", "0" * 64),
        ("column_sha256", "0" * 64),
        ("upstream_revision", "different"),
        ("index_policy", "remapped"),
    ],
)
def test_record_artifact_binding_mismatch_rejected(
    artifact: tuple[Path, np.ndarray], field: str, value: object
) -> None:
    directory, _ = artifact
    loaded = load_dmark(config(directory), 13)
    observed = record([3, 4], [2], "bidirectional")
    receipt = binding(loaded)
    receipt[field] = value
    observed["recipe"]["dmark_artifact"] = receipt
    with pytest.raises(ValueError, match=f"binding mismatch: {field}"):
        score_record(
            observed,
            key=42,
            tokenizer=TinyTokenizer(13),
            upstream=loaded,
            dmark_bitmap=str(directory),
        )
    loaded.bitmap.close()


def test_distinct_valid_artifact_cannot_reuse_bound_record(
    artifact: tuple[Path, np.ndarray], tmp_path: Path
) -> None:
    directory, matrix = artifact
    original = load_dmark(config(directory), 13)
    observed = record([3, 4], [2], "bidirectional")
    observed["recipe"]["dmark_artifact"] = binding(original)
    alternate = write_artifact(tmp_path / "alternate", 1 - matrix)
    other = load_dmark(config(alternate), 13)
    with pytest.raises(ValueError, match="binding mismatch: row_sha256"):
        score_record(
            observed,
            key=42,
            tokenizer=TinyTokenizer(13),
            upstream=other,
            dmark_bitmap=str(alternate),
        )
    original.bitmap.close()
    other.bitmap.close()


@pytest.mark.parametrize("receipt", [None, [], {}])
def test_incomplete_or_malformed_record_binding_rejected(
    artifact: tuple[Path, np.ndarray], receipt: object
) -> None:
    directory, _ = artifact
    observed = record([3, 4], [2], "bidirectional")
    observed["recipe"]["dmark_artifact"] = receipt
    with pytest.raises(ValueError, match="artifact binding"):
        score_record(
            observed,
            key=42,
            tokenizer=TinyTokenizer(),
            dmark_bitmap=str(directory),
        )


def test_single_token_without_prompt_has_no_native_trial(
    artifact: tuple[Path, np.ndarray],
) -> None:
    directory, _ = artifact
    result = score_record(
        record([3], [], "predict-bidirectional"),
        key=42,
        tokenizer=TinyTokenizer(),
        dmark_bitmap=str(directory),
    )
    assert result["score"] == 0
    assert result["terms"] == 0
    assert result["left_hits"] == [False]
    assert result["right_hits_diagnostic"] == [False]


@pytest.mark.parametrize(
    ("changes", "vocab_size", "message"),
    [
        ({"key": 9}, 16, "key mismatch"),
        ({"gamma": 0.25}, 16, "gamma mismatch"),
        ({}, 24, "vocabulary mismatch"),
    ],
)
def test_requested_configuration_mismatch_rejected(
    artifact: tuple[Path, np.ndarray],
    changes: dict,
    vocab_size: int,
    message: str,
) -> None:
    directory, _ = artifact
    with pytest.raises(ValueError, match=message):
        load_dmark(replace(config(directory), **changes), vocab_size)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("key", 8),
        ("ratio", 0.25),
        ("vocab_size", 24),
        ("upstream_revision", "another-revision"),
        ("packing_order", "row_major"),
        ("checksum_sha256", ""),
    ],
)
def test_inconsistent_metadata_rejected(
    artifact: tuple[Path, np.ndarray], field: str, value: object
) -> None:
    directory, _ = artifact
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["col_major"][field] = value
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError):
        load_dmark(config(directory), 16)


@pytest.mark.parametrize("filename", ["bitmap_row.bin", "bitmap_col.bin"])
def test_checksum_corruption_rejected(
    artifact: tuple[Path, np.ndarray], filename: str
) -> None:
    directory, _ = artifact
    path = directory / filename
    data = bytearray(path.read_bytes())
    data[0] ^= 128
    path.write_bytes(data)
    with pytest.raises(ValueError, match="checksum mismatch"):
        load_dmark(config(directory), 16)


@pytest.mark.parametrize(
    "ratio", [None, True, "0.5", float("nan"), float("inf"), 0, 1]
)
def test_invalid_metadata_ratio_rejected(
    artifact: tuple[Path, np.ndarray], ratio: object
) -> None:
    directory, _ = artifact
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    for order in ("row_major", "col_major"):
        metadata[order]["ratio"] = ratio
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="ratio must be finite"):
        load_dmark(config(directory), 16)


def test_valid_checksums_do_not_hide_wrong_transpose(
    artifact: tuple[Path, np.ndarray],
) -> None:
    directory, _ = artifact
    column = directory / "bitmap_col.bin"
    data = bytearray(column.read_bytes())
    data[0] ^= 128
    column.write_bytes(data)
    path = directory / "metadata.json"
    metadata = json.loads(path.read_text())
    metadata["col_major"]["checksum_sha256"] = hashlib.sha256(data).hexdigest()
    path.write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="transpose mismatch"):
        load_dmark(config(directory), 16)


def test_truncated_bitmap_rejected(artifact: tuple[Path, np.ndarray]) -> None:
    directory, _ = artifact
    (directory / "bitmap_row.bin").write_bytes(b"short")
    with pytest.raises(ValueError, match="file size mismatch"):
        load_dmark(config(directory), 16)


def test_legacy_single_file_rejected(tmp_path: Path) -> None:
    path = tmp_path / "legacy.bin"
    path.write_bytes(b"not-the-directory-format")
    with pytest.raises(ValueError, match="directory"):
        load_dmark(config(path), 16)


def test_invalid_strategy_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="strategy"):
        config(tmp_path, "left-only")


def test_reused_loader_still_checks_record_configuration(
    artifact: tuple[Path, np.ndarray],
) -> None:
    directory, _ = artifact
    loaded = load_dmark(config(directory), 16)
    with pytest.raises(ValueError, match="key mismatch"):
        score_record(
            record([3, 4], [2], "bidirectional"),
            key=9,
            tokenizer=TinyTokenizer(),
            dmark_bitmap=str(directory),
            upstream=loaded,
        )
    loaded.bitmap.close()


def test_out_of_vocabulary_detection_rejected(
    artifact: tuple[Path, np.ndarray],
) -> None:
    directory, _ = artifact
    with pytest.raises(
        ValueError, match="outside eligible tokenizer vocabulary"
    ):
        score_record(
            record([16], [2], "bidirectional"),
            key=42,
            tokenizer=TinyTokenizer(),
            dmark_bitmap=str(directory),
        )


def test_transpose_validation_spans_multiple_blocks(tmp_path: Path) -> None:
    matrix = np.random.default_rng(17).integers(
        0, 2, size=(520, 520), dtype=np.uint8
    )
    directory = write_artifact(tmp_path / "blocks", matrix)
    loaded = DMarkBitmapArtifact(directory)
    np.testing.assert_array_equal(loaded.get_col(519), matrix[:, 519])
    loaded.close()
