"""Dependency fixtures only: no pretrained imports, weights or GPU work."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace
from typing import Any

import pytest

from watermarking import models

DependencyFixture = tuple[
    ModuleType, ModuleType, list[tuple[str, str, dict[str, Any]]]
]


def supported_mask(*, inputs_embeds: Any) -> None:
    pass


def old_mask(*, input_embeds: Any) -> None:
    pass


def positional_mask(inputs_embeds: Any, /) -> None:
    pass


def generic_mask(**kwargs: Any) -> None:
    pass


@pytest.fixture
def dependencies(
    monkeypatch: pytest.MonkeyPatch,
) -> DependencyFixture:
    calls: list[tuple[str, str, dict[str, Any]]] = []

    class Loader:
        def __init__(self, kind: str) -> None:
            self.kind = kind

        def from_pretrained(self, model_id: str, **options: Any) -> Any:
            calls.append((self.kind, model_id, options))
            if self.kind == "tokenizer":
                return SimpleNamespace(mask_token_id=7)
            return SimpleNamespace(
                to=lambda device: SimpleNamespace(eval=lambda: "model")
            )

    transformers = ModuleType("transformers")
    transformers.__version__ = "5.2.0"
    transformers.AutoTokenizer = Loader("tokenizer")
    transformers.AutoModel = Loader("llada1")
    transformers.AutoModelForCausalLM = Loader("llada21")
    masking = ModuleType("transformers.masking_utils")
    masking.create_bidirectional_mask = supported_mask
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.masking_utils", masking)
    return transformers, masking, calls


@pytest.mark.parametrize(
    "version", ["4.49.0", "4.57.1", "4.57.6", "5.0.0", "5.3.0", None]
)
def test_unverified_versions_fail_before_allocation(
    dependencies: DependencyFixture,
    version: str | None,
) -> None:
    transformers, _, calls = dependencies
    transformers.__version__ = version
    with pytest.raises(RuntimeError, match="DEPENDENCY: llada21") as caught:
        models.load_model("llada21", device="cpu")
    assert "python -m pip install -e '.[models]'" in str(caught.value)
    assert "5.2.0" in str(caught.value)
    assert not calls


@pytest.mark.parametrize(
    "helper", [None, old_mask, positional_mask, generic_mask]
)
def test_incompatible_api_fails_before_allocation(
    dependencies: DependencyFixture,
    helper: Any,
) -> None:
    _, masking, calls = dependencies
    masking.create_bidirectional_mask = helper
    with pytest.raises(RuntimeError, match="DEPENDENCY: llada21"):
        models.load_model("llada21", device="cpu")
    assert not calls


@pytest.mark.parametrize(
    "missing", ["transformers", "transformers.masking_utils"]
)
def test_missing_requested_module_is_actionable(
    dependencies: DependencyFixture,
    monkeypatch: pytest.MonkeyPatch,
    missing: str,
) -> None:
    _, _, calls = dependencies
    monkeypatch.setitem(sys.modules, missing, None)
    with pytest.raises(RuntimeError, match="DEPENDENCY: llada21"):
        models.load_model("llada21", device="cpu")
    assert not calls


@pytest.mark.parametrize(
    "name", ["transformers", "transformers.masking_utils"]
)
@pytest.mark.parametrize(
    "error",
    [
        ModuleNotFoundError("missing transitive package", name="third_party"),
        ImportError("transitive symbol failure"),
    ],
)
def test_transitive_import_errors_are_not_suppressed(
    dependencies: DependencyFixture,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    error: ImportError,
) -> None:
    _, _, calls = dependencies
    original = models.import_module

    def failing_import(module: str) -> ModuleType:
        if module == name:
            raise error
        return original(module)

    monkeypatch.setattr(models, "import_module", failing_import)
    with pytest.raises(type(error)) as caught:
        models.load_model("llada21", device="cpu")
    assert caught.value is error
    assert not calls


def test_supported_profile_loads_pinned_checkpoint(
    dependencies: DependencyFixture,
) -> None:
    _, _, calls = dependencies
    model, tokenizer, spec = models.load_model(
        "llada21", device="cpu", local_files_only=True
    )
    assert model == "model"
    assert tokenizer.mask_token_id == 7
    assert spec.mask_token_id == 7
    assert [call[0] for call in calls] == ["tokenizer", "llada21"]
    for _, model_id, options in calls:
        assert model_id == models.MODEL_SPECS["llada21"].model_id
        assert options["revision"] == models.MODEL_SPECS["llada21"].revision
        assert options["trust_remote_code"] is True
        assert options["local_files_only"] is True


def test_llada1_keeps_its_existing_loading_path(
    dependencies: DependencyFixture,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    transformers, _, calls = dependencies
    transformers.__version__ = "4.49.0"
    monkeypatch.setitem(sys.modules, "transformers.masking_utils", None)
    models.load_model("llada1", device="cpu")
    assert [call[0] for call in calls] == ["tokenizer", "llada1"]


@pytest.mark.parametrize(
    "settings, message",
    [
        ({"family": "unknown"}, "family"),
        ({"family": "llada21", "dtype": "unknown"}, "dtype"),
        ({"family": "llada21", "model_id": ""}, "model_id"),
    ],
)
def test_existing_validation_precedes_dependency_checks(
    dependencies: DependencyFixture,
    settings: dict[str, Any],
    message: str,
) -> None:
    transformers, _, calls = dependencies
    transformers.__version__ = "4.49.0"
    with pytest.raises(ValueError, match=message):
        models.load_model(device="cpu", **settings)
    assert not calls


def test_custom_id_is_not_assigned_pinned_revision(
    dependencies: DependencyFixture,
) -> None:
    _, _, calls = dependencies
    _, _, spec = models.load_model(
        "llada21", model_id="custom/fixture", device="cpu"
    )
    assert spec.revision is None
    assert all(call[2]["revision"] is None for call in calls)
