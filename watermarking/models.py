"""Lazy, pinned Hugging Face loading; importing this module fetches nothing.

IDs, revisions and mask IDs match the production HF backend receipts. LLaDA1
uses AutoModel; LLaDA2.1 uses AutoModelForCausalLM for its checkpoint class,
not for autoregressive decoding. Both require checkpoint remote code.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from inspect import Parameter, signature
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    family: str
    model_id: str
    revision: str | None
    mask_token_id: int


MODEL_SPECS: dict[str, ModelSpec] = {
    "llada1": ModelSpec(
        "llada1",
        "GSAI-ML/LLaDA-8B-Instruct",
        "08b83a6feb34df1a6011b80c3c00c7563e963b07",
        126336,
    ),
    "llada21": ModelSpec(
        "llada21",
        "inclusionAI/LLaDA2.1-mini",
        "20e64e2ad21644d0e5248586ed9c942cdd45de0f",
        156895,
    ),
}


def _llada21_dependency_error(detail: str) -> RuntimeError:
    return RuntimeError(
        f"DEPENDENCY: llada21 requires the verified Transformers 5.2.0 "
        f"profile with create_bidirectional_mask(inputs_embeds=...): "
        f"{detail}. From the repository root, install with "
        "python -m pip install -e '.[models]'. Confirm all external "
        "consumers are terminal before updating a shared environment."
    )


def _check_llada21_dependencies() -> None:
    """Reject unverified versions/APIs before any checkpoint allocation.

    Only missing requested modules are translated. Transitive dependency
    failures propagate unchanged; this preflight never patches model code.
    """
    try:
        transformers = import_module("transformers")
    except ModuleNotFoundError as error:
        if error.name != "transformers":
            raise
        raise _llada21_dependency_error(
            "transformers is not installed"
        ) from error
    version = getattr(transformers, "__version__", None)
    if version != "5.2.0":
        raise _llada21_dependency_error(f"installed version is {version!r}")
    try:
        masking = import_module("transformers.masking_utils")
    except ModuleNotFoundError as error:
        if error.name != "transformers.masking_utils":
            raise
        raise _llada21_dependency_error("masking_utils is missing") from error
    create_mask = getattr(masking, "create_bidirectional_mask", None)
    if not callable(create_mask):
        raise _llada21_dependency_error(
            "create_bidirectional_mask is missing or not callable"
        )
    parameter = signature(create_mask).parameters.get("inputs_embeds")
    if parameter is None or parameter.kind not in {
        Parameter.POSITIONAL_OR_KEYWORD,
        Parameter.KEYWORD_ONLY,
    }:
        raise _llada21_dependency_error(
            "create_bidirectional_mask lacks the inputs_embeds keyword"
        )


def load_model(
    family: str,
    *,
    model_id: str | None = None,
    revision: str | None = None,
    device: str = "cuda",
    dtype: str = "bfloat16",
    local_files_only: bool = False,
) -> tuple[Any, Any, ModelSpec]:
    """Load on one explicit device, without auto-offload or forward patches.

    A custom ID is not assigned another checkpoint's pinned revision. Its
    tokenizer must expose its mask token ID. Downloads occur only in this
    function, and only when local_files_only is false.
    """
    if family not in MODEL_SPECS:
        raise ValueError("family must be 'llada1' or 'llada21'")

    import torch

    target = torch.device(device)
    if target.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dtypes = {
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
        "float32": torch.float32,
    }
    if dtype not in dtypes:
        raise ValueError("dtype must be bfloat16, float16 or float32")
    default = MODEL_SPECS[family]
    resolved_id = default.model_id if model_id is None else model_id
    if not resolved_id:
        raise ValueError("model_id cannot be empty")
    resolved_revision = revision
    if revision is None and resolved_id == default.model_id:
        resolved_revision = default.revision

    if family == "llada21":
        _check_llada21_dependencies()

    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    options = {
        "revision": resolved_revision,
        "trust_remote_code": True,
        "local_files_only": local_files_only,
    }
    tokenizer = AutoTokenizer.from_pretrained(resolved_id, **options)
    mask_id = getattr(tokenizer, "mask_token_id", None)
    if mask_id is None:
        if resolved_id != default.model_id:
            raise ValueError("custom checkpoint tokenizer has no mask token")
        mask_id = default.mask_token_id
    loader = AutoModel if family == "llada1" else AutoModelForCausalLM
    model = (
        loader.from_pretrained(
            resolved_id,
            torch_dtype=dtypes[dtype],
            **options,
        )
        .to(target)
        .eval()
    )
    spec = ModelSpec(family, resolved_id, resolved_revision, int(mask_id))
    return model, tokenizer, spec
