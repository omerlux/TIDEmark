# TIDEmark: Joint Token Watermarking for Diffusion Language Models via Multi-Marginal Optimal Transport

**Omer Luxembourg, Dor Tsur, Haim H. Permuter**

[Paper (arXiv placeholder)](https://arxiv.org/abs/ARXIV_ID)
| [Usage](USAGE.md)
| [Citation](#citation)
| [MIT license](LICENSE)

> Paper link and citation metadata will be updated when the preprint is available.

## Overview

Watermarks for autoregressive language models typically operate one token
at a time. Diffusion language models (DLMs) instead generate text through
successive steps that update multiple token positions in parallel.
In this work, we exploit parallel token generation to watermark multiple
tokens jointly, aiming to strengthen detection without changing their
individual distributions.

To construct a watermark over several token distributions at once, we
leverage multi-marginal optimal transport and introduce **TIDEmark**
(**T**ransport-based **I**nteraction for **D**istortion-free **E**mbedding
of water**mark**s). TIDEmark coordinates token choices using token-pair
watermark scores. We make joint watermarking computationally tractable
through a tree-structured interaction graph, combining belief propagation
(BP) with the Sinkhorn algorithm for entropy-regularized transport.

![Schematic token-level KGW/HeavyWater preferences and TIDEmark Chain links.](assets/token-watermarking.png)

## Method

<img src="assets/figure1.svg" width="100%" alt="Figure 1. TIDEmark: joint watermarking and detection.">

**Figure 1: TIDEmark: joint watermarking and detection.** The dLLM supplies
recorded token distributions $p_1,\ldots,p_7$. TIDEmark uses Sinkhorn with BP
to fit a joint coupling across all watermark states, favoring high watermark
scores. A key-derived state $s$ selects the conditional distribution used for
joint tree sampling. The detector reuses the key and the block's graph
structure. The blue and gold curves illustrate unwatermarked and watermarked
score distributions, respectively.

Whether tokens are watermarked separately or jointly is distinct from
**when** watermarking is applied. We consider two insertion timings:
**Block-ready** and **Token-commit**. At Token-commit, watermarking is applied
before the tokens selected for update are written; later denoising steps can
use the watermarked tokens as context.

For fixed recorded token distributions, TIDEmark's optimal joint coupling
preserves each input marginal after averaging over the prescribed
side-information distribution. This fixed-input guarantee does not establish
marginal preservation during adaptive token-commit generation or preservation
of the full text distribution. See [implementation settings](USAGE.md#method-details)
for candidate truncation, numerical residuals and recorded-marginal timing.

## Experiments

### Detection–quality tradeoff

![Figure 2. Detection–quality tradeoff on Multi-News with LLaDA-Instruct.](assets/figure2.png)

**TPR@5% versus $\Delta$ROUGE-L on Multi-News (LLaDA-Instruct).**
$\Delta$ROUGE-L uses the common clean reference of 26.9 minus watermarked
ROUGE-L, so upper left is better. Gold denotes TIDEmark (ours); Co+tilt and
Ch+tilt use $\delta=0.25$ and $\delta=0.5$, respectively.
The dashed line is the frontier of the included displayed point estimates.

<details>
<summary>Additional experiment: entropy-budget sampling (EB)</summary>

![Detection-quality tradeoffs under EB-sampler.](assets/eb-tradeoffs.png)

**Detection-quality tradeoffs under EB-sampler.**
TPR at a target 5% FPR versus $\Delta$Pass@1 (left) and CE (right).
Circles and squares denote token-commit and block-ready insertion.
TIDEmark point labels indicate post-fit tilt strength $\delta$.
The experiment uses HumanEval and LLaDA-Instruct.

</details>

[Full experimental setup and results in the paper](https://arxiv.org/abs/ARXIV_ID)
*(arXiv link placeholder)*.

## Quick start

Python **3.10+** and a suitable PyTorch installation are required.
Install from this directory; model generation also needs compatible weights
and sufficient GPU memory.

```bash
python -m pip install -e '.[models]'

python generate.py \
  --model-family llada1 --method tidemark --level block --topology chain \
  --prompt "Explain why the sky is blue." --output marked.jsonl

python detect.py \
  --inputs marked.jsonl --key 42 --output marked.scored.jsonl
```

The installed `mot-generate`, `mot-detect` and `mot-evaluate` commands are
equivalent to the three Python entrypoints and work outside the checkout.
See [usage and evaluation](USAGE.md) for LLaDA 2.1, EB sampling, dilated
forests, clean controls, calibration, optional baselines and all flags.

## References

- **TIDEmark preprint:** [arXiv:ARXIV_ID](https://arxiv.org/abs/ARXIV_ID)
  *(placeholder; replace with the paper's identifier)*.
- Kirchenbauer et al., [A Watermark for Large Language Models](https://arxiv.org/abs/2301.10226).
- Gloaguen et al., [Watermarking Diffusion Language Models](https://arxiv.org/abs/2509.24368).
- [DMark: Order-Agnostic Watermarking for Diffusion Large Language Models](https://arxiv.org/abs/2510.02902).
- [HeavyWater / SimplexWater implementation](https://github.com/DorTsur/HeavyWater_SimplexWater).

## Citation

Replace the marked fields when the preprint is available:

```bibtex
@misc{tidemark2026,
  title         = {TIDEmark: Joint Token Watermarking for Diffusion Language Models via Multi-Marginal Optimal Transport},
  author        = {Omer Luxembourg and Dor Tsur and Haim H. Permuter},
  year          = {2026},
  eprint        = {ARXIV_ID},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/ARXIV_ID}
}
```

## License

Code is distributed under the [MIT license](LICENSE), including retained
upstream attribution. Figure 1 is the paper's original artwork; its embedded
Noto Emoji assets retain their [notice](assets/figure1-NOTICE.txt) and
[Apache 2.0 terms](assets/Apache-2.0.txt). Model weights and external baseline artifacts are not
included. Optional baseline requirements and licensing boundaries are
documented in [Usage](USAGE.md#optional-baselines).
