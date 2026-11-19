# Usage

## Installation

From the repository root, install the PyTorch wheel appropriate for your
device, then:

```bash
python -m pip install -e '.[models]'
python generate.py --help
python detect.py --help
python evaluate.py --help
```

Python 3.10+ is supported. The model extra pins Transformers 5.2.0 for the
LLaDA 2.1 checkpoint's bidirectional-mask API. Model loading uses pinned
revisions and `trust_remote_code=True`; review upstream model code and terms.
Use `--local-files-only` with cached weights to disallow downloads.

The installed commands are `mot-generate`, `mot-detect` and `mot-evaluate`.
The method flag is `--method tidemark`. Historical `gmot` commands and saved
records remain readable as a compatibility alias; new recipes and detector
outputs use `tidemark`.
The source archive contains the CLI scripts, tests, example prompts and figures.
A wheel also installs supplementary files under
`share/mot-watermarking` beneath the installation data directory.

## Generation

```bash
# Whole-block Chain coupling.
python generate.py --model-family llada1 --method tidemark \
  --level block --topology chain \
  --prompt "Explain why the sky is blue." --output marked.jsonl

# LLaDA 2.1 retains its native threshold/edit schedule.
python generate.py --model-family llada21 --method tidemark \
  --level block --topology balanced \
  --prompt "Explain why the sky is blue." --output marked-llada21.jsonl

# LLaDA 1.0 commit Chain: allow multi-token updates explicitly.
python generate.py --method tidemark --level commit --steps 128 \
  --prompt "Explain why the sky is blue." --output commit.jsonl

# Entropy-budget sampling; only LLaDA 1.0 uses EB.
python generate.py --method tidemark --level commit --sampler eb --gamma-eb 1 \
  --prompt "Explain why the sky is blue." --output eb.jsonl

# Dilated forest, with genuine CUDA Graph execution.
python generate.py --method tidemark --level commit --topology dilated \
  --dilation-stride 5 --solver-backend cuda_graph \
  --prompt "Explain why the sky is blue." --output dilated.jsonl
```

Prompt files use one object per line, for example
`{"id": "example-0", "prompt": "Explain optimal transport."}`. Pass
`--inputs prompts.jsonl` instead of `--prompt`. Sampling seed is
`--seed + row_index`; the watermark key is a separate `--key`.
`--trace-output trace.jsonl` saves replay updates. Existing outputs are never
overwritten; partial generation is not resumed across source changes.

### Main options

| Axis | Flags |
|---|---|
| Model | `--model-family llada1/llada21`, `--model-id`, `--revision`, `--device`, `--dtype` |
| Method | `--method tidemark/hw/clean/native_clean/kgw/gumbel/dmark/wmdlm` |
| Timing | `--level token/block/commit` |
| Graph | `--topology chain/balanced/middle_star/dilated`, `--dilation-stride` |
| Schedule | `--steps`, `--sampler low_confidence/eb`, `--gamma-eb`, `--early-stop/--no-early-stop` |
| LLaDA 2.1 editing | `--threshold`, `--editing-threshold`, `--max-post-steps` |
| Token distributions | `--input-temperature`, `--proposal-temperature`, `--top-p`, `--cap` |
| Coupling | `--epsilon`, `--states`, `--normalization joint/table`, `--max-iterations`, `--tolerance` |
| Output | `--output-temperature`, `--solver-backend torch/cuda_graph` |

Defaults are example settings, not a selection of the paper working point.
`--cap 0` is uncapped. No sequence length, state count or fitting budget is
silently reduced. Finite fits that miss tolerance warn and retain their
diagnostics; nonfinite fits fail. CUDA Graph requests require CUDA and never
silently fall back to eager execution.

## Method details

- **Block-ready:** cache first-commit marginals, resolve the native block, then
  couple and resample it. Later cached marginals were conditioned on the
  original native commits; resampling does not recompute them.
- **Token-commit:** couple selected positions within a native update.
  Supported topologies are Chain and Dilated. Ordinary Chain needs at least
  one coupled pair over the run; with LLaDA 1.0 low-confidence sampling,
  reduce `--steps` explicitly to allow multiple selected positions.
- **HeavyWater:** `--method hw --level token` uses position-addressed
  states; `--level block` uses independent token transports sharing a block
  state. Ordinary pair-only TIDEmark on singleton token updates is rejected.
- **Dilated forest:** edges connect positions at exactly the declared stride,
  including prompt and cross-block anchors. No missing positions are
  reconnected. Selected tokens are variables, known neighbours are fixed,
  and masked neighbours are marginalized over complete eligible rows.
  Each public block/residue has its own state address. Supported fitting is
  Table normalization, output temperature 1, and eager or CUDA Graph execution.
- **Marginals:** the fit constrains retained token marginals averaged over
  the secret-state target. Cap/top-p truncation changes the original model
  distribution; output temperature other than 1 can change fitted marginals.
- **Stopping:** EOS stopping is on by default. LLaDA 1.0 resolves the prefix;
  LLaDA 2.1 completes its active native canvas and requires observed stability.
  Exhausting an edit budget is not reported as convergence.

Generate a categorical control by changing `--method tidemark` to `--method clean`
while preserving the relevant distribution and schedule parameters.
`--method native_clean` instead keeps the native proposals; it is a different
control law and must not be silently interchanged with categorical clean.

## Detection and evaluation

```bash
python detect.py --inputs marked.jsonl --key 42 --output marked.scored.jsonl
```

Public token-record detection needs no model weights, probabilities, candidate
supports or private generation trace. Store the prompt token IDs and original
public block bounds: EOS does not rebuild a smaller graph. Ordinary commit
Chain detection scores all observed pairs within each block; dilated detection
uses the recorded public forest. Text-only detection requires the exact
tokenizer and geometry; run `python detect.py --help` for those arguments.
Dilated detection requires token records because text alone lacks prompt anchors.

Scores are readouts, not automatically Gaussian p-values. Optional
`--key-null-trials 255 --seed 42` adds a separately labelled random-key test.
For empirical detection evaluation, prepare disjoint clean calibration and
clean test prompts, generate with matching recipes, then score both:

```bash
python evaluate.py \
  --positive marked.scored.jsonl --clean clean.scored.jsonl \
  --calibration calibration.scored.jsonl \
  --seed 42 --bootstrap 1000 --output detection.results.json
```

The evaluator reports tie-corrected AUC, TPR at calibrated 1/5/10% FPR,
held-out clean FPR, counts and percentile bootstrap 95% CIs. Calibration is
refitted in each bootstrap draw. Incompatible recipes are rejected.
Small calibration sets cannot resolve very low FPRs precisely.
Task accuracy, pass@1 and reference-model perplexity require separate task
evaluators; detection metrics alone are not quality evidence.

## Optional baselines

- **KGW / Gumbel:** included position-keyed PCG64 variants, not claims to
  reproduce context-hash defaults from another paper. Use `--method kgw`
  or `--method gumbel`; token and block timings are supported.
- **DMark:** included packed-artifact adapter, without the upstream Python
  package. Requires a compatible external directory supplied with
  `--dmark-bitmap`, containing `metadata.json`, `bitmap_row.bin` and
  `bitmap_col.bin`. Loading validates key/gamma, vocabulary identity-prefix
  policy, SHA256s, file sizes and the complete row/column transpose.
  Strategies are `--dmark-strategy bidirectional/predict-bidirectional`.
  Detection counts left-context hits, including repeated pairs; right-context
  hits are diagnostic only. The bitmap's tokenizer provenance must match.
- **WM-DLM:** requires a separately installed
  [upstream package](https://github.com/eth-sri/diffusion-lm-watermark) at
  revision `380a4bef75879c28ebcfaf954f1974deb0d54980`. No verified reuse
  license was found for that snapshot; obtain appropriate terms before use
  or redistribution. Its fixed key42, gamma0.25, delta2 and topk50 recipe
  is not replaced by generic baseline defaults.

DMark and WM-DLM use `--level token`; incompatible block timing fails.
Weights and bitmap artifacts are not distributed. The code's MIT license
does not grant rights to external models, data or optional baseline packages.

## Tests

```bash
python -m pip install -e '.[models,dev]'
python -m pytest
ruff check .
ruff format --check .
pyright
```

Numerical and offline model fixtures run without downloaded weights.
CUDA-specific tests skip when CUDA is unavailable, rather than counting
CPU execution as GPU validation. The explicit long reference benchmark is
opt-in with `OTWM_RUN_SLOW=1`.
