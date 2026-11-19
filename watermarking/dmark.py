"""Project-owned packed DMark storage and native left-context readout."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from .baselines import MarkingConfig


@dataclass(frozen=True)
class BitmapMeta:
    vocab_size: int
    ratio: float
    key: int
    packing_order: str
    upstream_revision: str
    checksum_sha256: str

    @classmethod
    def parse(cls, raw: Any, order: str) -> BitmapMeta:
        if not isinstance(raw, Mapping):
            raise ValueError(f"missing {order} bitmap metadata")
        vocab = raw.get("vocab_size")
        ratio = raw.get("ratio")
        key = raw.get("key")
        revision = raw.get("upstream_revision")
        checksum = raw.get("checksum_sha256")
        if type(vocab) is not int or vocab <= 0 or vocab % 8:
            raise ValueError(
                "bitmap vocabulary must be a positive multiple of 8"
            )
        if isinstance(ratio, bool) or not isinstance(ratio, (int, float)):
            raise ValueError("bitmap ratio must be finite and in (0, 1)")
        if not math.isfinite(ratio) or not 0 < ratio < 1:
            raise ValueError("bitmap ratio must be finite and in (0, 1)")
        if type(key) is not int:
            raise ValueError("bitmap key must be an integer")
        if raw.get("packing_order") != order:
            raise ValueError(f"wrong packing order for {order}")
        if not isinstance(revision, str) or not revision:
            raise ValueError("missing bitmap upstream revision")
        if (
            not isinstance(checksum, str)
            or len(checksum) != 64
            or any(char not in "0123456789abcdef" for char in checksum)
        ):
            raise ValueError("missing or invalid bitmap SHA256 checksum")
        return cls(vocab, float(ratio), key, order, revision, checksum)

    def validate_config(self, *, key: int, gamma: float) -> None:
        for name, actual, expected in (
            ("key", self.key, key),
            ("gamma", self.ratio, gamma),
        ):
            if actual != expected:
                raise ValueError(
                    f"DMark bitmap {name} mismatch: "
                    f"artifact={actual}, requested={expected}"
                )


def read_bitmap_metadata(
    artifact_dir: str | Path,
) -> tuple[BitmapMeta, BitmapMeta]:
    directory = Path(artifact_dir)
    if not directory.exists():
        raise FileNotFoundError(f"DMark bitmap not found: {directory}")
    if not directory.is_dir():
        raise ValueError(
            "DMark requires a packed artifact directory, not a legacy "
            "single bitmap file"
        )
    raw = json.loads((directory / "metadata.json").read_text())
    if not isinstance(raw, dict):
        raise ValueError("DMark metadata must be a JSON object")
    row = BitmapMeta.parse(raw.get("row_major"), "row_major")
    col = BitmapMeta.parse(raw.get("col_major"), "col_major")
    for name in ("vocab_size", "ratio", "key", "upstream_revision"):
        if getattr(row, name) != getattr(col, name):
            raise ValueError(f"row/column metadata disagree on {name}")
    return row, col


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class DMarkBitmapArtifact:
    """Read the development paired, big-endian packed-bit directory format."""

    def __init__(self, artifact_dir: str | Path) -> None:
        self.dir = Path(artifact_dir)
        self.meta_row, self.meta_col = read_bitmap_metadata(self.dir)
        size = self.vocab_size * (self.vocab_size // 8)
        for filename, meta in (
            ("bitmap_row.bin", self.meta_row),
            ("bitmap_col.bin", self.meta_col),
        ):
            path = self.dir / filename
            if path.stat().st_size != size:
                raise ValueError(f"packed bitmap file size mismatch: {path}")
            if _sha256_file(path) != meta.checksum_sha256:
                raise ValueError(f"bitmap checksum mismatch: {path}")
        shape = (self.vocab_size, self.vocab_size // 8)
        self._rows = np.memmap(
            self.dir / "bitmap_row.bin",
            dtype=np.uint8,
            mode="r",
            shape=shape,
        )
        self._cols = np.memmap(
            self.dir / "bitmap_col.bin",
            dtype=np.uint8,
            mode="r",
            shape=shape,
        )
        self._validate_transpose()

    @property
    def vocab_size(self) -> int:
        return self.meta_row.vocab_size

    def validate_config(
        self, *, key: int, gamma: float, vocab_size: int
    ) -> None:
        self.meta_row.validate_config(key=key, gamma=gamma)
        if self.vocab_size < vocab_size:
            raise ValueError(
                "DMark bitmap vocabulary mismatch: "
                f"artifact={self.vocab_size}, requested={vocab_size}; "
                "artifact is smaller than the eligible vocabulary"
            )

    def _validate_transpose(self) -> None:
        # Checksums alone cannot establish that two valid files are transposes.
        for start in range(0, self.vocab_size, 512):
            end = min(start + 512, self.vocab_size)
            rows = np.unpackbits(self._rows[start:end], axis=1, bitorder="big")
            transposed = np.packbits(rows.T, axis=1, bitorder="big")
            if not np.array_equal(
                transposed, self._cols[:, start // 8 : end // 8]
            ):
                raise ValueError("DMark row/column transpose mismatch")

    def _vector(
        self, packed: np.memmap, index: int, device: str
    ) -> torch.Tensor:
        if not 0 <= index < self.vocab_size:
            raise ValueError("DMark token outside bitmap vocabulary")
        bits = np.unpackbits(packed[index], bitorder="big").astype(np.bool_)
        return torch.from_numpy(bits).to(device=device)

    def get_row(self, x: int, *, device: str = "cpu") -> torch.Tensor:
        return self._vector(self._rows, x, device)

    def get_col(self, y: int, *, device: str = "cpu") -> torch.Tensor:
        return self._vector(self._cols, y, device)

    def close(self) -> None:
        del self._rows
        del self._cols


@dataclass(frozen=True)
class DMarkWatermark:
    config: MarkingConfig
    bitmap: DMarkBitmapArtifact
    effective_vocab_size: int


def native_readout(
    tokens: Sequence[int],
    prompt: Sequence[int],
    bitmap: DMarkBitmapArtifact,
    gamma: float,
) -> dict[str, Any]:
    """Match development replay: count repeats, no invented context."""
    if any(not 0 <= token < bitmap.vocab_size for token in (*prompt, *tokens)):
        raise ValueError("DMark token outside bitmap vocabulary")
    left_hits: list[bool] = []
    right_hits: list[bool] = []
    for position, token in enumerate(tokens):
        left = (
            tokens[position - 1]
            if position
            else (prompt[-1] if prompt else None)
        )
        left_hits.append(
            bool(bitmap.get_row(left)[token]) if left is not None else False
        )
        right_hits.append(
            bool(bitmap.get_col(tokens[position + 1])[token])
            if position + 1 < len(tokens)
            else False
        )
    trials = len(tokens) if prompt else max(len(tokens) - 1, 0)
    hits = sum(left_hits)
    z_score = (
        (hits - gamma * trials) / math.sqrt(trials * gamma * (1 - gamma))
        if trials
        else 0.0
    )
    return {
        "method": "dmark",
        "score": z_score,
        "terms": trials,
        "score_units": "native_left_z",
        "calibration": "analytical_z_not_empirically_validated",
        "native_p_value": None,
        "green_count": hits,
        "detection_rate": hits / trials if trials else 0.0,
        "left_hits": left_hits,
        "right_hits_diagnostic": right_hits,
        "repetition_policy": "count_all_occurrences",
        "detector_rule": "development_left_context_no_eos_filter",
    }
