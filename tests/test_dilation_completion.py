"""Finite last-iterate fitting must not block generated/scored records."""

from __future__ import annotations

import json
import math
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from watermarking import cli


class Tokenizer:
    eos_token_id = 6

    def __len__(self) -> int:
        return 8

    def __call__(self, text: str, **kwargs: object) -> dict:
        return {"input_ids": torch.tensor([[2, 3, 4, 2, 3]])}

    def decode(self, tokens: list[int], **kwargs: object) -> str:
        return " ".join(map(str, tokens))


class Model:
    device = torch.device("cpu")

    def __call__(self, tokens: torch.Tensor, **kwargs: object) -> object:
        logits = torch.zeros((*tokens.shape, 8))
        logits[..., 1] = 0.4
        logits[..., 7] = -20
        return SimpleNamespace(logits=logits)


@pytest.mark.parametrize("family", ["llada1", "llada21"])
@pytest.mark.parametrize("timing", ["block", "commit"])
def test_nonconverged_dilation_completes_generation_and_detection(
    family: str,
    timing: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        cli,
        "load_model",
        lambda *args, **kwargs: (
            Model(),
            Tokenizer(),
            SimpleNamespace(
                mask_token_id=7,
                model_id="offline-fixture",
                revision="v1",
            ),
        ),
    )
    generated = tmp_path / "generated.jsonl"
    scored = tmp_path / "scored.jsonl"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cli.generate_main(
            [
                "--model-family",
                family,
                "--method",
                "tidemark",
                "--topology",
                "dilated",
                "--level",
                timing,
                "--prompt-format",
                "raw",
                "--prompt",
                "fixture",
                "--max-new-tokens",
                "8",
                "--block-length",
                "4",
                "--steps",
                "4",
                "--states",
                "3",
                "--cap",
                "2",
                "--epsilon",
                "0.3",
                "--max-iterations",
                "1",
                "--tolerance",
                "1e-15",
                "--no-early-stop",
                "--threshold",
                "0",
                "--max-post-steps",
                "1",
                "--device",
                "cpu",
                "--output",
                str(generated),
            ]
        )
    row = json.loads(generated.read_text())
    fits = row["diagnostics"]["fit_events"]
    assert any(not fit["diagnostics"]["converged"] for fit in fits)
    assert all(
        fit["diagnostics"]["iterations"] == 1
        and math.isfinite(fit["diagnostics"]["residual"])
        for fit in fits
    )
    assert any("retaining the last iterate" in str(w.message) for w in caught)
    assert len(row["token_ids"]) == 8
    cli.detect_main(["--inputs", str(generated), "--output", str(scored)])
    result = json.loads(scored.read_text())
    assert math.isfinite(result["detection"]["score"])
    assert result["diagnostics"]["fit_events"] == fits
