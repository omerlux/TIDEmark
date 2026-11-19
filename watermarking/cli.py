"""Ordinary argparse commands; configuration is explicit, not inferred."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from .baselines import (
    Marker,
    MarkingConfig,
    load_dmark,
    load_wmdlm,
    validate_baseline_dependencies,
)
from .detection import key_randomization_test, score_record
from .evaluation import evaluate
from .io import canonical_method, read_jsonl, validate_record, write_record
from .models import load_model
from .sampler import DRAW_SEED_POLICY, SAMPLER_VERSION, SamplingConfig, sample
from .transport import TransportConfig

METHODS = (
    "tidemark",
    "hw",
    "clean",
    "native_clean",
    "kgw",
    "gumbel",
    "dmark",
    "wmdlm",
)
TOPOLOGIES = ("chain", "balanced", "middle_star", "dilated")


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return parsed


def _model_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--model-family",
        choices=("llada1", "llada21"),
        default="llada1",
    )
    parser.add_argument("--model-id", help="HF model ID or local model folder")
    parser.add_argument("--revision", help="pin model and tokenizer revision")
    parser.add_argument("--local-files-only", action="store_true")


def _public_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--method", type=canonical_method, choices=METHODS)
    parser.add_argument("--level", choices=("token", "block", "commit"))
    parser.add_argument("--topology", choices=TOPOLOGIES)
    parser.add_argument("--dilation-stride", type=_positive_int)
    parser.add_argument("--block-length", type=_positive_int)
    parser.add_argument("--states", type=_positive_int)
    parser.add_argument("--gamma", type=float)
    parser.add_argument("--key", type=int, default=42)
    parser.add_argument(
        "--dmark-bitmap",
        type=Path,
        metavar="DIRECTORY",
        help="packed artifact directory (metadata, row and column files)",
    )


def generation_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate text with explicit native diffusion schedules.",
        allow_abbrev=False,
    )
    _model_arguments(parser)
    _public_arguments(parser)
    parser.set_defaults(
        method="tidemark",
        level=None,
        topology="chain",
        block_length=32,
        states=256,
        gamma=None,
        dilation_stride=5,
    )
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument(
        "--inputs",
        type=Path,
        help='JSONL with {"id": ..., "prompt": ...}',
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--prompt-format",
        choices=("raw", "chat"),
        default="chat",
    )
    parser.add_argument("--max-new-tokens", type=_positive_int, default=256)
    parser.add_argument("--steps", type=_positive_int, default=256)
    parser.add_argument(
        "--sampler",
        choices=("low_confidence", "eb"),
        default="low_confidence",
        help="LLaDA1 schedule; LLaDA2.1 retains its threshold/edit loop",
    )
    parser.add_argument(
        "--gamma-eb",
        type=float,
        default=1.0,
        help="EB entropy budget in bits (sum entropy minus largest entropy)",
    )
    parser.add_argument(
        "--early-stop",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="EOS stop after prefix resolution; LL21 waits for stability",
    )
    parser.add_argument(
        "--trace-output",
        type=Path,
        help="stream accepted/provisional token updates as a separate JSONL",
    )
    parser.add_argument("--input-temperature", type=float, default=0.7)
    parser.add_argument("--proposal-temperature", type=float, default=0.0)
    parser.add_argument("--output-temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--cap", type=int, default=20, help="0 means uncapped")
    parser.add_argument("--epsilon", type=float, default=0.03)
    parser.add_argument(
        "--normalization",
        choices=("joint", "table"),
        default="table",
    )
    parser.add_argument("--max-iterations", type=_positive_int, default=300)
    parser.add_argument("--tolerance", type=float, default=1e-5)
    parser.add_argument(
        "--solver-backend",
        choices=("torch", "cuda_graph"),
        default="torch",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16"),
        default="bfloat16",
    )
    parser.add_argument("--threshold", type=float, default=0.7)
    parser.add_argument("--editing-threshold", type=float, default=0.5)
    parser.add_argument("--max-post-steps", type=int, default=16)
    parser.add_argument("--delta", type=float, default=2.0)
    parser.add_argument(
        "--dmark-strategy",
        choices=("bidirectional", "predict-bidirectional"),
        default="bidirectional",
    )
    parser.add_argument("--context-temperature", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser


def _prompts(args: argparse.Namespace) -> list[dict[str, Any]]:
    records = (
        [{"id": 0, "prompt": args.prompt}]
        if args.prompt is not None
        else list(read_jsonl(args.inputs))
    )
    if not records:
        raise ValueError("input contains no prompts")
    ids = []
    for index, record in enumerate(records):
        if not isinstance(record.get("prompt"), str) or not record["prompt"]:
            raise ValueError(f"input row {index} needs a nonempty prompt")
        record.setdefault("id", index)
        if not isinstance(record["id"], (str, int)):
            raise ValueError("prompt IDs must be strings or integers")
        ids.append(record["id"])
    if len(ids) != len(set(ids)):
        raise ValueError("prompt IDs must be unique")
    return records


def generate_main(argv: list[str] | None = None) -> None:
    parser = generation_parser()
    args = parser.parse_args(argv)
    if args.level is None:
        args.level = "token" if args.method in {"dmark", "wmdlm"} else "block"
    if args.gamma is None:
        args.gamma = 0.25 if args.method == "wmdlm" else 0.5
    try:
        transport = TransportConfig(
            states=args.states,
            epsilon=args.epsilon,
            max_iter=args.max_iterations,
            tolerance=args.tolerance,
            normalization=args.normalization,
            backend=args.solver_backend,
            output_temperature=args.output_temperature,
            top_p=args.top_p,
            cap=args.cap,
        )
        marking = MarkingConfig(
            method=args.method,
            level=args.level,
            topology=args.topology,
            key=args.key,
            transport=transport,
            gamma=args.gamma,
            delta=args.delta,
            dmark_bitmap=str(args.dmark_bitmap) if args.dmark_bitmap else None,
            dmark_strategy=args.dmark_strategy,
            context_temperature=args.context_temperature,
            dilation_stride=args.dilation_stride,
            input_temperature=args.input_temperature,
        )
        sampling = SamplingConfig(
            family=args.model_family,
            level=args.level,
            max_new_tokens=args.max_new_tokens,
            block_length=args.block_length,
            steps=args.steps,
            input_temperature=args.input_temperature,
            proposal_temperature=args.proposal_temperature,
            threshold=args.threshold,
            editing_threshold=args.editing_threshold,
            max_post_steps=args.max_post_steps,
            sampler=args.sampler,
            gamma_eb=args.gamma_eb,
            early_stop=args.early_stop,
        )
        validate_baseline_dependencies(marking)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        parser.error(str(exc))
    if (
        args.method == "tidemark"
        and (
            args.max_new_tokens == 1
            or (args.level == "block" and args.block_length == 1)
            or (
                args.level == "commit"
                and args.model_family == "llada1"
                and args.sampler == "low_confidence"
                and args.steps == args.max_new_tokens
            )
        )
        and args.topology != "dilated"
    ):
        parser.error(
            "pair-only TIDEmark needs at least two tokens per coupling. For "
            "LLaDA1 commit-time, reduce --steps explicitly; no step budget "
            "is changed automatically."
        )
    prompts = _prompts(args)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    if args.trace_output is not None:
        if args.trace_output.resolve() == args.output.resolve():
            parser.error("--trace-output must differ from --output")
        if args.trace_output.exists():
            parser.error(f"refusing to overwrite {args.trace_output}")
    if args.seed < 0:
        parser.error("seed must be nonnegative")
    if args.solver_backend == "cuda_graph" and not args.device.startswith(
        "cuda",
    ):
        parser.error("CUDA Graph fitting requires --device cuda")
    model, tokenizer, spec = load_model(
        args.model_family,
        model_id=args.model_id,
        revision=args.revision,
        device=args.device,
        dtype=args.dtype,
        local_files_only=args.local_files_only,
    )
    eos = (
        getattr(model.generation_config, "eos_token_id", None)
        if hasattr(
            model,
            "generation_config",
        )
        else None
    )
    if eos is None:
        eos = getattr(tokenizer, "eos_token_id", None)
    eos_ids = (
        ()
        if eos is None
        else tuple(eos)
        if isinstance(
            eos,
            (list, tuple),
        )
        else (int(eos),)
    )
    if args.early_stop and not eos_ids:
        parser.error(
            "model/tokenizer has no EOS token; use --no-early-stop explicitly"
        )
    sampling = replace(
        sampling,
        vocab_size=len(tokenizer),
        eos_token_ids=eos_ids,
    )
    marker = Marker(
        marking,
        tokenizer=tokenizer,
        mask_token_id=spec.mask_token_id,
        device=args.device,
    )
    recipe = {
        **asdict(sampling),
        **asdict(transport),
        "method": args.method,
        "level": args.level,
        "topology": args.topology,
        "model_id": spec.model_id,
        "revision": spec.revision,
        "gamma": args.gamma,
        "delta": args.delta,
        "dmark_strategy": args.dmark_strategy,
        "context_temperature": args.context_temperature,
        "prompt_format": args.prompt_format,
        "vocab_size": len(tokenizer),
        "mask_token_id": spec.mask_token_id,
        "sampler_version": SAMPLER_VERSION,
        "draw_seed_policy": DRAW_SEED_POLICY,
        "eligible_token_policy": "tokenizer_vocabulary_excluding_mask",
        "dilation_stride": args.dilation_stride,
        "public_position_origin": "generated_token_0",
        "dilation_state_law": (
            "right_endpoint_block_residue_v1"
            if args.topology == "dilated"
            else None
        ),
    }
    if args.method == "dmark":
        bitmap = marker.upstream.bitmap
        recipe["dmark_artifact"] = {
            "vocab_size": bitmap.vocab_size,
            "eligible_vocab_size": len(tokenizer),
            "row_sha256": bitmap.meta_row.checksum_sha256,
            "column_sha256": bitmap.meta_col.checksum_sha256,
            "upstream_revision": bitmap.meta_row.upstream_revision,
            "index_policy": "identity_prefix_no_remapping",
        }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack:
        stream = stack.enter_context(args.output.open("x", encoding="utf-8"))
        trace_stream = None
        if args.trace_output is not None:
            args.trace_output.parent.mkdir(parents=True, exist_ok=True)
            trace_stream = stack.enter_context(
                args.trace_output.open("x", encoding="utf-8"),
            )
        for index, prompt in enumerate(prompts):
            marker.pair_edges = 0
            rendered = prompt["prompt"]
            if args.prompt_format == "chat":
                rendered = tokenizer.apply_chat_template(
                    [{"role": "user", "content": rendered}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
            prompt_ids = tokenizer(
                rendered,
                return_tensors="pt",
                add_special_tokens=False,
            )["input_ids"].to(model.device)
            seed = args.seed + index
            upstream = args.method in {"dmark", "wmdlm"}

            def on_event(
                event: dict[str, Any],
                record_id: str | int = prompt["id"],
                request_seed: int = seed,
            ) -> None:
                if trace_stream is not None:
                    write_record(
                        trace_stream,
                        {
                            "schema_version": 1,
                            "id": record_id,
                            "seed": request_seed,
                            "recipe": recipe,
                            "event": {
                                **event,
                                "token_texts": [
                                    tokenizer.decode(
                                        [token],
                                        skip_special_tokens=True,
                                        clean_up_tokenization_spaces=False,
                                    )
                                    for token in event["token_ids"]
                                ],
                            },
                        },
                    )

            result = sample(
                model,
                prompt_ids,
                mask_token_id=spec.mask_token_id,
                config=sampling,
                seed=seed,
                intervene=(
                    None
                    if args.method == "native_clean" or upstream
                    else marker.intervene
                ),
                bias_logits=marker.bias_logits if upstream else None,
                on_event=on_event if trace_stream is not None else None,
                context_intervene=(
                    marker.intervene_context
                    if args.topology == "dilated" and args.method == "tidemark"
                    else None
                ),
            )
            if args.method == "tidemark" and marker.pair_edges == 0:
                raise RuntimeError(
                    "the schedule produced no coupled pairs: TIDEmark has no "
                    "watermark signal. Use a larger coupling block or, for "
                    "LLaDA1 commit-time, fewer --steps to commit multiple "
                    "tokens per update."
                )
            record = {
                "schema_version": 1,
                "id": prompt["id"],
                "seed": seed,
                "prompt": prompt["prompt"],
                "prompt_token_ids": prompt_ids[0].tolist(),
                "text": tokenizer.decode(
                    result.token_ids,
                    skip_special_tokens=True,
                ),
                "token_ids": result.token_ids,
                "public_blocks": result.diagnostics["public_blocks"],
                "recipe": recipe,
                "diagnostics": result.diagnostics,
            }
            record["token_pieces"] = [
                tokenizer.decode(
                    [token],
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                for token in result.token_ids
            ]
            for event in record["diagnostics"]["token_events"]:
                event["token_texts"] = [
                    tokenizer.decode(
                        [token],
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=False,
                    )
                    for token in event["token_ids"]
                ]
            write_record(stream, record)
            print(f"generated {index + 1}/{len(prompts)}: {prompt['id']}")


def _tokenizer(
    family: str,
    model_id: str | None,
    revision: str | None,
    local_files_only: bool,
) -> Any:
    from transformers import AutoTokenizer

    from .models import MODEL_SPECS

    spec = MODEL_SPECS[family]
    return AutoTokenizer.from_pretrained(
        model_id or spec.model_id,
        revision=revision or (spec.revision if model_id is None else None),
        trust_remote_code=True,
        local_files_only=local_files_only,
    )


def detect_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score public tokens/text without model weights.",
        allow_abbrev=False,
    )
    _model_arguments(parser)
    _public_arguments(parser)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--inputs", type=Path)
    inputs.add_argument("--text")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--max-new-tokens",
        type=_positive_int,
        help="original generation budget for text-only block geometry",
    )
    parser.add_argument(
        "--prompt-length",
        type=int,
        help="original encoded prompt length (required for LLaDA2.1 text)",
    )
    parser.add_argument("--key-null-trials", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    if args.key_null_trials < 0:
        parser.error("key-null trials must be nonnegative")
    tokenizer = None
    if args.text is not None:
        if args.topology == "dilated":
            parser.error(
                "dilated detection requires --inputs with saved prompt IDs "
                "and public block bounds; text alone lacks prompt anchors"
            )
        required = (
            "method",
            "level",
            "topology",
            "block_length",
            "states",
            "max_new_tokens",
        )
        missing = [name for name in required if getattr(args, name) is None]
        if missing:
            parser.error(
                "--text requires explicit "
                + ", ".join("--" + name.replace("_", "-") for name in missing)
            )
        if args.model_family == "llada21" and (
            args.prompt_length is None or args.prompt_length < 0
        ):
            parser.error(
                "LLaDA2.1 text detection requires original --prompt-length"
            )
        tokenizer = _tokenizer(
            args.model_family,
            args.model_id,
            args.revision,
            args.local_files_only,
        )
        prompt_length = args.prompt_length or 0
        blocks = []
        lo = 0
        index = (
            prompt_length // args.block_length
            if args.model_family == "llada21"
            else 0
        )
        first_size = (
            args.block_length - prompt_length % args.block_length
            if args.model_family == "llada21"
            else args.block_length
        )
        while lo < args.max_new_tokens:
            hi = min(
                lo + (first_size if not blocks else args.block_length),
                args.max_new_tokens,
            )
            blocks.append({"block_index": index, "lo": lo, "hi": hi})
            lo, index = hi, index + 1
        tokens = tokenizer.encode(args.text, add_special_tokens=False)
        records = [
            {
                "schema_version": 1,
                "id": 0,
                "text": args.text,
                "token_ids": tokens,
                "prompt_token_ids": [],
                "public_blocks": blocks,
                "recipe": {
                    "family": args.model_family,
                    "method": args.method,
                    "level": args.level,
                    "topology": args.topology,
                    "block_length": args.block_length,
                    "states": args.states,
                    "max_new_tokens": args.max_new_tokens,
                    "gamma": args.gamma if args.gamma is not None else 0.5,
                    "delta": 2.0,
                    "dmark_strategy": "bidirectional",
                    "context_temperature": 0.5,
                },
            }
        ]
    else:
        records = list(read_jsonl(args.inputs))
    if not records:
        parser.error("input contains no records")
    for record in records:
        validate_record(record)
    identities = {
        (
            canonical_method(args.method or record["recipe"]["method"]),
            record["recipe"].get("model_id"),
            record["recipe"].get("revision"),
            record["recipe"]["family"],
        )
        for record in records
    }
    if len(identities) != 1:
        parser.error("score one method/model recipe per input file")
    for record in records:
        for name in (
            "level",
            "topology",
            "block_length",
            "states",
            "gamma",
            "dilation_stride",
        ):
            explicit = getattr(args, name)
            if explicit is not None and explicit != record["recipe"].get(name):
                parser.error(f"--{name} disagrees with the stored recipe")
        method = canonical_method(args.method or record["recipe"]["method"])
        if method in {"dmark", "wmdlm"} and tokenizer is None:
            recipe = record["recipe"]
            tokenizer = _tokenizer(
                recipe["family"],
                recipe["model_id"],
                recipe["revision"],
                args.local_files_only,
            )
    upstream_processor = None
    method = canonical_method(args.method or records[0]["recipe"]["method"])
    recipe = records[0]["recipe"]
    if method == "wmdlm":
        upstream_processor = load_wmdlm(
            tokenizer,
            "cpu",
            recipe["context_temperature"],
        )
    elif method == "dmark":
        if tokenizer is None:
            raise ValueError("DMark requires its tokenizer")
        upstream_processor = load_dmark(
            MarkingConfig(
                "dmark",
                "token",
                "chain",
                args.key,
                TransportConfig(),
                gamma=recipe["gamma"],
                delta=recipe["delta"],
                dmark_bitmap=(
                    str(args.dmark_bitmap) if args.dmark_bitmap else None
                ),
                dmark_strategy=recipe["dmark_strategy"],
            ),
            len(tokenizer),
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        for record in records:
            detection = score_record(
                record,
                key=args.key,
                method=args.method,
                tokenizer=tokenizer,
                upstream=upstream_processor,
                dmark_bitmap=(
                    str(args.dmark_bitmap) if args.dmark_bitmap else None
                ),
            )
            if args.key_null_trials:
                detection.update(
                    key_randomization_test(
                        record,
                        key=args.key,
                        method=args.method,
                        trials=args.key_null_trials,
                        seed=args.seed,
                    )
                )
            write_record(stream, {**record, "detection": detection})
            print(f"scored {record['id']}: {detection['score']:.6g}")


def evaluate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Held-out detection evaluation with bootstrap CIs.",
        allow_abbrev=False,
    )
    parser.add_argument("--positive", type=Path, required=True)
    parser.add_argument("--clean", type=Path, required=True)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bootstrap", type=_positive_int, default=1000)
    args = parser.parse_args(argv)
    if args.output.exists():
        parser.error(f"refusing to overwrite {args.output}")
    result = evaluate(
        list(read_jsonl(args.positive)),
        list(read_jsonl(args.clean)),
        list(read_jsonl(args.calibration)),
        seed=args.seed,
        bootstrap=args.bootstrap,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(json.dumps(result["metrics"], indent=2))
