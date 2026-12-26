<div align="center">

<h1>When Is Enough Enough?</h1>
<p><strong>Dual-Head Conditional Selection &amp; Sufficiency Control for Adaptive Multi-Hop RAG</strong></p>

<p>
  <a href="https://huggingface.co/zhiwuyazhe-fjr/dual-head-multihop-rag"><img src="https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Models-FFD21E?style=flat-square" alt="Hugging Face Models"></a>
  <img src="https://img.shields.io/badge/Backbone-ModernBERT%20149M-1B4965?style=flat-square" alt="Backbone ModernBERT 149M">
  <img src="https://img.shields.io/badge/Unit%20Tests-33%20Passing-147D73?style=flat-square" alt="33 Unit Tests Passing">
  <img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License">
  <img src="https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square" alt="Python 3.11+">
</p>

<p>
  <a href="#highlights">Highlights</a> &middot;
  <a href="#closed-pool-results">Benchmark Results</a> &middot;
  <a href="#149m-vs-7b-self-check">149M vs. 7B Self-Check</a> &middot;
  <a href="#downstream-readers">Downstream Readers</a> &middot;
  <a href="#loading-checkpoints-hugging-face">Checkpoints</a> &middot;
  <a href="#quickstart">Quickstart</a> &middot;
  <a href="#citation">Citation</a>
</p>

</div>

> **One 149M cross-encoder that jointly decides *what to retrieve next* and *when to stop*.** Under matched candidate pools and training budgets (`exp-v3`), our decoupled dual-head controller beats zero-shot **GTE-ModernBERT** by up to **+20.8 Para-F1** (`cond_dual` conflict gate on `2Wiki-Confirm`) and matched-budget fine-tuned independent reranking (`ft_indep k=2`) by **+2.27 to +17.06 pp** (`cond_dual suff_stop`, `p ≤ 0.003`; up to **+21.00 pp** with conflict gating). Against prompted **Qwen2.5-7B-Instruct** (~51× as many verifier parameters) yes/no self-checking sharing the same selector, fixed-threshold 149M control (`τ=0.65` vs. 7B `τ=0.50`) achieves **+9.9 to +13.4 pp Para-F1** at **1.58×–2.54× lower online P50 latency** (**+9.2 to +13.3 pp** vs. best swept 7B threshold; *trading lower unanswerable rejection, 68% vs. 96%*). Downstream, `errpref+perm suff_stop` lifts **Llama-3.1-8B** HotpotQA EM to **62.4%** (vs. **62.6%** gold-evidence reference).

<p align="center">
  <img src="assets/figures/fig_teaser_problem.png" width="96%" alt="Illustrative 4-hop bridge-comparison walkthrough contrasting fixed k=2 independent reranking, dual-head suff_stop alone, and conflict-gated stopping." />
</p>

<p align="center">
  <img src="assets/figures/fig_study_overview.png" width="96%" alt="Three-stage adaptive multi-hop RAG pipeline: candidate-protected packing, shared 149M dual-head encoder, and conflict-gated stopping with optional BM25 recovery." />
</p>

---

## Highlights

- **Beats zero-shot and fine-tuned independent rerankers under matched pools.**
  - vs. official zero-shot **`Alibaba-NLP/gte-reranker-modernbert-base`** (`frozen_gte`, single eval, fixed `k=2`): **+20.8 pp** on disjoint OOD `2Wiki-Confirm` (`cond_dual joint_conflict_stop`: `.7277 → .9355`) and **+19.8 pp** on `MuSiQue-Ans` (`cond_dual_errpref joint_conflict_stop`: `.5825 → .7803`).
  - vs. matched-budget fine-tuned independent reranking (`ft_indep`, fixed `k=2`, 2,630 steps / 21,040 examples): `cond_dual suff_stop` wins on all four benchmarks (**+2.27** HotpotQA, **+8.56** MuSiQue-Ans, **+17.06** 2Wiki OOD, **+16.40** `2Wiki-Confirm`; paired cluster bootstrap `p ≤ 0.003`). With `joint_conflict_stop`, `cond_dual` gains **+2.15 pp** on HotpotQA and **+21.00 pp** on `2Wiki-Confirm`.
- **149M beats prompted 7B stopping verification on the accuracy–latency frontier.** Both methods share the same `cond_dual_s42` gain-based selector and differ in stopping verification (`n=150` seed-42 subsets). Against prompted `Qwen2.5-7B-Instruct` (~7.61B, **~51×** more parameters), 149M `cond_dual` (`τ=0.65`) improves Para-F1 by **+9.9 to +13.4 pp** over 7B at `τ=0.50` (**+9.2 to +13.3 pp** vs. best swept 7B threshold), saves **968–1,981** extra input tokens/q, and runs **1.58×–2.54× faster** in separate online `batch_size=1` P50 latency profiling (`n=100`, 7B fixed at `τ=0.50`). *(Honest trade-off: 7B self-checking achieves higher rejection on unanswerable MuSiQue items, **96.0%** vs. **68.0%**.)*
- **Stronger rankings still stop early on 4-hop chains—conflict gating unlocks them.** Combining out-of-fold error-prefix mining (`errpref`) and sufficiency-head prefix-permutation consistency (`perm`) pushes `2Wiki-Confirm` 4-hop full-chain recall (FCR) to **88.67%** (`k=4`) and **96.44%** (`k=5`), cuts real-prefix flips on each model's own terminated length-≥3 prefixes from **4.98% → 2.83%** on `2Wiki-Confirm`, and lowers 4-hop unrecoverable ranking failure to **2.4%–3.6%**. Yet `errpref+perm` halts prematurely at **0.00%** 4-hop FCR under `suff_stop` (**25.76% / 24.00%** on 2Wiki / `2Wiki-Confirm` with `joint_conflict_stop`). On base `cond_dual` (**0.30% / 0.22%** 4-hop FCR under `suff_stop`), overriding premature stops with `joint_conflict_stop` raises 4-hop FCR to **68.48% / 66.00%** while retaining **54.1%–65.3%** unanswerable rejection across the four GTE-initialized dual-head variants (base `cond_dual`: **57.1%**; vs. **0.5%–0.8%** for `errpref` + `meta_stopper`).
- **Real downstream gains across distinct LLM reader families.** Feeding selected passages to frozen **`Qwen2.5-7B-Instruct`** and **`Meta-Llama-3.1-8B-Instruct`** (`n=500`/split, seed 42) raises EM by **+4.2 to +17.2 pp** over `ft_indep k=2` (`cond_dual joint_conflict_stop`). On HotpotQA with Llama-3.1-8B, `cond_dual_errpref_perm suff_stop` reaches **62.4% EM** vs. **62.6%** gold-evidence reference (**−0.2 pp**).
- **Coarse-to-fine pruning & leakage-audited BM25 recovery.** Using `ft_indep_s42` to prune candidate pools to Top-8 before conflict-gated dual-head selection reduces MuSiQue candidate-level encoder calls by **38.7%** (`74.7 → 45.8`) with **+0.10 pp** same-seed F1 (`76.6%` vs. `76.5%`). Audited one-shot BM25 recovery logs zero leakage hits across all 6 config pairs under shared `exclude_docs` filtering.

---

## Closed-Pool Results

Trained model families report **3-seed means** (`seeds=[42, 1024, 2026]`; `n=500` per answerable split, `n=250` for `MuSiQue-Unans`). `frozen_gte` is a single deterministic zero-shot evaluation. Source: `results/exp-v3/closed_pool_agg.json`.

| Model Family | Stopping Policy | HotpotQA F1 | MuSiQue-Ans F1 | 2Wiki OOD F1 | 2Wiki-Confirm F1 | Unans. Rej. |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `frozen_gte` *(zero-shot GTE, 1 eval)* | Fixed `k=2` | .8430 | .5825 | .7500 | .7277 | — |
| `ft_indep` *(matched-budget indep.)* | Fixed `k=2` | .8990 | .6690 | .7287 | .7254 | — |
| `modernbert_dual`† | `suff_stop` | .8590 | .6412 | .8414 | .8326 | 64.3% |
| `cond_gain_only`† | Adaptive | .9098 | .7423 | .9106 | .9132 | 3.1% |
| `cond_dual` | `suff_stop` | .9217 | .7545 | .8993 | .8894 | 68.0% |
| `cond_dual` | `joint_conflict_stop` | .9205 | .7667 | **.9307** | **.9355** | 57.1% |
| `cond_dual_errpref` | `joint_conflict_stop` | **.9380** | **.7803** | .9289 | .9139 | 65.3% |
| `cond_dual_errpref_perm` | `suff_stop` | .9330 | .7671 | .8960 | .8727 | **68.9%** |
| `cond_dual_errpref_perm` | `joint_conflict_stop` | .9365 | .7735 | .9293 | .9134 | 58.0% |

<sub>† Invoked the dev 15% premature-stop fallback (`cond_gain_only` s1024: 15.67%; `modernbert_dual`: 16.67%–20.67%). Peak answerable F1 with learned `meta_stopper`: HotpotQA `.9447` (`errpref`, 0.8% unans. rej.) and `.9437` (`errpref+perm`, 0.5% unans. rej.). Per-comparison highlights: `cond_dual suff_stop` beats `ft_indep k=2` by **+2.27 to +17.06 pp** (all `p ≤ 0.003`); `cond_dual joint_conflict_stop` beats `ft_indep k=2` by **+2.15 pp** (HP) to **+21.00 pp** (2Wiki-C) and `frozen_gte` by **+20.8 pp** (2Wiki-C); `errpref joint_conflict_stop` beats `frozen_gte` by **+19.8 pp** (MQ).</sub>

---

## 149M vs. 7B Self-Check

Comparing **149M `cond_dual`** (`τ=0.65`) against prompted **`Qwen2.5-7B-Instruct`** (~7.61B, **~51×** more parameters) yes/no self-checking on matched `n=150` seed-42 subsets (**both methods share the same `cond_dual_s42` gain-based selector and differ in stopping verification**). Online `batch_size=1` end-to-end P50 latency is profiled separately on `n=100` seed-42 subsets on the same single NVIDIA RTX 4090 GPU (and includes selector runtime; `results/exp-v3/llm_selfcheck_pareto.json`):

| Benchmark | Step AUROC (149M vs. 7B) | Para-F1 (Dual `τ=.65` / 7B `τ=.50`) | Best-τ 7B F1 *(Δ)* | Online P50 Latency (149M vs. 7B) | Extra Input Tokens Saved |
| --- | :---: | :---: | :---: | :---: | ---: |
| **HotpotQA** | **.9387** vs. .8093 | **.9047** vs. .7713 *(+13.3 pp)* | .7713 *(+13.3 pp)* | **191 ms** vs. 302 ms *(1.58×)* | **968** tok/q |
| **MuSiQue-Ans** | **.8945** vs. .7777 | **.7568** vs. .6577 *(+9.9 pp)* | .6653 *(+9.2 pp)* | **277 ms** vs. 701 ms *(2.54×)* | **1,981** tok/q |
| **2Wiki OOD** | **.8834** vs. .8331 | **.9003** vs. .7663 *(+13.4 pp)* | .7709 *(+12.9 pp)* | **210 ms** vs. 474 ms *(2.25×)* | **1,618** tok/q |

<sub>**Honest trade-off:** On `MuSiQue-Unans` (`n=100`), prompted 7B self-checking achieves higher unanswerable rejection (**96.0%** vs. **68.0%**) at `τ=0.50` (`2,011` extra input tokens/q) and lower premature stopping on MuSiQue/2Wiki. Note that **panel (a)** below mixes sample scopes: x-axis P50 latency is measured on `n=100` seed-42 subsets, while y-axis Para-F1 uses `n=150` for `Dual-Adp` / `Qwen-7B SC @0.5` and `n=500` seed-42 for `ft_indep k=2` / `Dual-JC`.</sub>

<p align="center">
  <img src="assets/figures/fig_pareto_pruning.png" width="96%" alt="Efficiency-accuracy frontiers comparing 149M dual-head control vs. Qwen2.5-7B self-checking (left) and Top-5/Top-8/Full coarse-to-fine pruning (right)." />
</p>

---

## Downstream Readers

Exact Match (EM, %, `n=500` per split, **seed 42**) with two distinct frozen LLM reader families (`results/exp-v3/reader_summary.json` & `reader2_summary.json`):

| Policy | Qwen2.5-7B-Instruct (HP / MQ / 2W / 2W-C) | Meta-Llama-3.1-8B-Instruct (HP / MQ / 2W / 2W-C) |
| --- | :---: | :---: |
| `no_evidence` *(closed-book)* | 19.0 / 4.2 / 24.8 / 27.8 | 19.4 / 5.4 / 23.8 / 27.2 |
| `ft_indep_k2` *(indep. baseline)* | 53.2 / 28.0 / 42.0 / 47.0 | 57.2 / 30.0 / 41.2 / 46.4 |
| `cond_dual_adp` (`suff_stop`) | 58.0 / 38.2 / 55.8 / 57.8 | 61.2 / 38.6 / 56.8 / 58.0 |
| `cond_dual_joint_conflict` | 57.8 / **38.4** / 55.6 / **59.8** | 61.4 / **40.6** / **58.4** / **60.6** |
| `cond_dual_errpref_perm_adp` (`suff_stop`) | **59.2** / 37.4 / **56.2** / 57.6 | **62.4** / 39.8 / 56.8 / 56.8 |
| *`gold_oracle` (gold-evidence reference)* | *60.2 / 50.4 / 60.2 / 64.6* | *62.6 / 52.8 / 62.6 / 64.6* |

<sub>Abbreviations: **HP** = HotpotQA, **MQ** = MuSiQue-Ans, **2W** = 2Wiki OOD, **2W-C** = `2Wiki-Confirm`. On HotpotQA with Llama-3.1-8B, `cond_dual_errpref_perm_adp` (`suff_stop`) reaches **62.4% EM** (**−0.2 pp** from the gold-evidence reference). On **4-hop subsets**, `joint_conflict_stop` lifts EM over `cond_dual_adp` by **+5.3 pp** on Qwen `2Wiki-Confirm` (`60.7% → 66.0%`), **+8.2 pp** on Llama 2Wiki (`61.8% → 70.0%`, gold reference `70.9%`), and **+6.0 pp** on Llama `2Wiki-Confirm` (`65.3% → 71.3%`).</sub>

---

## Loading Checkpoints (Hugging Face)

Five selected `seed 42` checkpoints (from the 7 trained families in `exp-v3`) are published at **[huggingface.co/zhiwuyazhe-fjr/dual-head-multihop-rag](https://huggingface.co/zhiwuyazhe-fjr/dual-head-multihop-rag)** (root = `cond_dual_s42`; additional variants under `variants/`):

| Repo Path | Checkpoint | Recommended Use Case | Locked `suff_stop` `τ` | Locked `JC` `(τ_suff, γ_gain)` |
| --- | --- | --- | ---: | :---: |
| `/` (root) | `cond_dual_s42` | Default dual-head selector (strongest 4-hop FCR w/ conflict gate) | `0.65` | `(0.10, 0.80)` |
| `variants/cond_dual_errpref_perm_s42` | `cond_dual_errpref_perm_s42` | `+errpref+perm` (lowest `2Wiki-Confirm` flip rate & MQ ECE; tied lowest 2Wiki 4h rank error) | `0.45` | `(0.15, 0.80)` |
| `variants/cond_dual_errpref_s42` | `cond_dual_errpref_s42` | `+errpref` (peak HP/MQ F1 w/ JC; 70.3% unans. rej. w/ `suff_stop`, 65.3% w/ JC) | `0.15` | `(0.15, 0.80)` |
| `variants/cond_dual_perm_s42` | `cond_dual_perm_s42` | `+perm` (lowest HotpotQA & 2Wiki ECE) | `0.60` | `(0.10, 0.80)` |
| `variants/ft_indep_s42` | `ft_indep_s42` | Independent coarse-pass ranker for Top-8 candidate pruning | — | — |

<sub>Performance highlights above summarize 3-seed family means (except reader EM and pruning, which use `seed 42`), while thresholds are the locked `seed 42` dev-calibrated values shipped with each checkpoint. Single-seed checkpoints can differ slightly from 3-seed means (e.g., `cond_dual_s42` JC on `2Wiki-Confirm`: `.9292` F1 / `60.7%` 4h FCR vs. `.9355` / `66.0%` 3-seed mean).</sub>

Load the default root dual-head checkpoint with the bundled helper API for single-candidate scoring (exact candidate-protected packing):

```python
import torch
from src.modeling import format_selected, load_selector, pack_input

HF_REPO_ID = "zhiwuyazhe-fjr/dual-head-multihop-rag"

model, tokenizer = load_selector(
    HF_REPO_ID,
    mode="dual",
    is_trained_checkpoint=True,
)
model.eval()

question = "Which film has the younger director, Film A or Film B?"
docs = [
    "Film A. Film A was directed by Director A.",
    "Film B. Film B was directed by Director B.",
    "Director A. Director A was born in 1988.",
]
selected = format_selected(docs, [0, 1])
input_ids, _ = pack_input(question, selected, docs[2], tokenizer, max_length=1024)
ids = torch.tensor([input_ids], dtype=torch.long)

with torch.no_grad():
    gain_prob, suff_prob = torch.sigmoid(model(input_ids=ids, attention_mask=torch.ones_like(ids)).logits[0]).tolist()

print(f"marginal gain={gain_prob:.3f}, sufficiency={suff_prob:.3f}")
```

<sub>For full trajectory-logged greedy selection and policy replay, use `run_closed_pool_record` and `replay_trajectory` in `src/modeling.py`.</sub>

To load any variant checkpoint directly with `transformers` (note: `ft_indep_s42` outputs 1 relevance logit, while dual-head variants output 2 logits `[gain, suff]`):

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SUBFOLDER = "variants/cond_dual_errpref_perm_s42"
tokenizer = AutoTokenizer.from_pretrained("zhiwuyazhe-fjr/dual-head-multihop-rag", subfolder=SUBFOLDER)
model = AutoModelForSequenceClassification.from_pretrained("zhiwuyazhe-fjr/dual-head-multihop-rag", subfolder=SUBFOLDER)
```

---

## Quickstart

```bash
# 1. Install dependencies (Python 3.11+ required for stdlib tomllib)
pip install -r requirements.txt

# 2. Run all 33 CPU-only unit tests (observed <1 s, no datasets or GPU required)
python -m unittest discover -s tests -v

# 3. Reproduce all 5 quantitative data figures (350 DPI, 6.30-in) from results/exp-v3/*.json
python scripts/make_figures_v3.py

# (Optional) Re-render the 3 flat-vector schematic figures (pre-bundled as .svg + .png in assets/figures/; requires Playwright + Chrome/Edge)
python scripts/make_figures_front.py
```

**Full GPU reproduction (`exp-v3`):** Observed at **~4.9 hours** wall-clock on a single **NVIDIA RTX 4090 (24 GB VRAM)** covering 21 fine-tuned checkpoints (7 families × 3 seeds), coarse-to-fine pruning, Qwen2.5-7B self-checking, online `batch_size=1` latency profiling, cross-family reader evaluation, 360×6 evidence interventions, and audited BM25 recovery:

```bash
# Edit dataset paths, local cached model paths, and pilot_manifest in configs/exp_v3.toml first
python scripts/run_exp_v3.py all \
  --config configs/exp_v3.toml \
  --run-dir runs/exp-v3
```

<sub>**Reproduction prerequisites:** `scripts/run_exp_v3.py` loads base models with `local_only=True` (pre-cache the exact revisions listed in `configs/exp_v3.toml` locally) and expects a `pilot_manifest` JSON containing `train_ids` and `holdout_ids` (100 excluded pilot IDs, not redistributed in this public repo). Sanitized aggregate results are under `results/exp-v3/`; configuration and source SHA-256 hashes are recorded in `results/exp-v3/run_manifest.json`.</sub>

---

## Repository Structure

```text
.
├── assets/figures/        # 5 data PNGs + 3 flat-vector schematic SVGs/PNGs (350 DPI)
├── configs/exp_v3.toml    # Exact experiment, split, training & evaluation config
├── results/exp-v3/        # 17 sanitized aggregate result files + 1 SHA-256 manifest
├── scripts/
│   ├── run_exp_v3.py      # End-to-end training, evaluation, reader & recovery runner
│   ├── make_figures_front.py  # Generates the 3 schematic SVGs (+ optional PNG render)
│   └── make_figures_v3.py     # Generates all 5 quantitative data PNGs from JSON
├── src/
│   ├── evidence.py        # Candidate-protected sequence packing
│   ├── pools.py           # Dataset parsers & anti-shortcut 2H+6 supervision builder
│   ├── metrics.py         # Para-F1, FCR, AUROC, four-cell attribution & bootstrap
│   ├── modeling.py        # Checkpoint loading & trajectory-logged greedy selection
│   ├── recovery.py        # Leakage-audited Okapi BM25 one-shot recovery pipeline
│   └── exp_v3_core.py     # errpref mining, conflict gate, meta-stopper, calibration
├── tests/                 # 33 CPU-only unit & regression tests
├── requirements.txt
└── LICENSE                # Apache License 2.0
```

---

## Citation

If you find this code, evaluation suite, or checkpoints helpful, please cite:

```bibtex
@misc{fan2026dualhead,
  author       = {Jiarui Fan},
  title        = {When Is Enough Enough? Learning Evidence Complementarity and Sufficiency for Adaptive {Multi-Hop} {RAG}},
  year         = {2026},
  howpublished = {\url{https://github.com/zhiwuyazhe-fjr/dual-head-multihop-rag}},
  note         = {Model weights: \url{https://huggingface.co/zhiwuyazhe-fjr/dual-head-multihop-rag}}
}
```

## License

Released under the [Apache License 2.0](LICENSE). This repository hosts code, tests, configurations, figures, and sanitized aggregate summaries only (no dataset redistributions or raw model weights).
