"""Use the real packed DMark adapter through the public inference commands."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from watermarking import cli
from watermarking.detection import score_record


class Tokenizer:
    eos_token_id = 12

    def __len__(self) -> int:
        return 13

    def __call__(self, text: str, **kwargs: object) -> dict:
        return {"input_ids": torch.tensor([[2, 3]])}

    def decode(self, tokens: list[int], **kwargs: object) -> str:
        return " ".join(map(str, tokens))


class Model:
    device = torch.device("cpu")

    def __call__(self, tokens: torch.Tensor, **kwargs: object) -> object:
        logits = torch.zeros((*tokens.shape, 16))
        logits[..., 1] = 0.5
        logits[..., 11] = -20
        logits[..., 13:] = 100
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("family", ["llada1", "llada21"])
@pytest.mark.parametrize(
    "strategy",
    ["bidirectional", "predict-bidirectional"],
)
def test_packed_dmark_cli_generation_detection_and_trace(
    family: str,
    strategy: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    matrix = np.random.default_rng(42).integers(
        0,
        2,
        size=(16, 16),
        dtype=np.uint8,
    )
    bitmap = tmp_path / "bitmap"
    bitmap.mkdir()
    metadata = {}
    for order, filename, values in (
        ("row_major", "bitmap_row.bin", matrix),
        ("col_major", "bitmap_col.bin", matrix.T),
    ):
        data = np.packbits(values, axis=1, bitorder="big").tobytes()
        (bitmap / filename).write_bytes(data)
        metadata[order] = {
            "vocab_size": 16,
            "ratio": 0.5,
            "key": 42,
            "packing_order": order,
            "upstream_revision": "seed42-fixture",
            "checksum_sha256": hashlib.sha256(data).hexdigest(),
        }
    (bitmap / "metadata.json").write_text(json.dumps(metadata))
    tokenizer = Tokenizer()
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *args, **kwargs: (
            Model(),
            tokenizer,
            SimpleNamespace(
                mask_token_id=11,
                model_id="offline-fixture",
                revision="v1",
            ),
        ),
    )
    monkeypatch.setattr(cli, "_tokenizer", lambda *args, **kwargs: tokenizer)
    generated = tmp_path / "generated.jsonl"
    scored = tmp_path / "scored.jsonl"
    trace = tmp_path / "trace.jsonl"
    cli.generate_main(
        [
            "--model-family",
            family,
            "--method",
            "dmark",
            "--dmark-bitmap",
            str(bitmap),
            "--dmark-strategy",
            strategy,
            "--prompt",
            "fixture",
            "--prompt-format",
            "raw",
            "--max-new-tokens",
            "8",
            "--block-length",
            "4",
            "--steps",
            "8",
            "--no-early-stop",
            "--threshold",
            "0",
            "--max-post-steps",
            "0",
            "--device",
            "cpu",
            "--output",
            str(generated),
            "--trace-output",
            str(trace),
        ]
    )
    row = json.loads(generated.read_text())
    assert row["recipe"]["level"] == "token"
    assert len(row["token_ids"]) == 8
    assert all(0 <= token < 13 and token != 11 for token in row["token_ids"])
    binding = row["recipe"]["dmark_artifact"]
    assert binding["vocab_size"] == 16
    assert binding["eligible_vocab_size"] == 13
    assert binding["index_policy"] == "identity_prefix_no_remapping"
    assert binding["row_sha256"] == metadata["row_major"]["checksum_sha256"]
    assert (
        json.loads(trace.read_text().splitlines()[-1])["event"]["token_ids"]
        == row["token_ids"]
    )
    cli.detect_main(
        [
            "--inputs",
            str(generated),
            "--output",
            str(scored),
            "--dmark-bitmap",
            str(bitmap),
        ]
    )
    result = json.loads(scored.read_text())["detection"]
    tokens = row["token_ids"]
    contexts = [row["prompt_token_ids"][-1], *tokens[:-1]]
    hits = sum(
        int(matrix[left, right])
        for left, right in zip(contexts, tokens, strict=True)
    )
    assert result["terms"] == 8
    assert result["green_count"] == hits
    assert result["score"] == pytest.approx((hits - 4) / math.sqrt(2))
    assert result["native_p_value"] is None
    with pytest.raises(ValueError, match="eligible tokenizer"):
        score_record(
            {**row, "token_ids": [15, *tokens[1:]]},
            key=42,
            tokenizer=tokenizer,
            dmark_bitmap=str(bitmap),
        )
