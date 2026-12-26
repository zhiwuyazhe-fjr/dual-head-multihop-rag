# When Is Enough Enough? Dual-Head Conditional Selection & Sufficiency Control for Adaptive Multi-Hop RAG

Code, configuration, sanitized 3-seed evaluation summaries (`exp-v3`), unit tests, and figure-generation scripts for decoupled marginal *gain* and full-chain *sufficiency* modeling inside a shared 149M-parameter ModernBERT cross-encoder.

<p align="center">
  <img src="assets/figures/fig_study_overview.png" width="96%" alt="Three-stage adaptive multi-hop RAG pipeline: candidate-protected packing, shared 149M dual-head encoder, and conflict-gated stopping with optional BM25 recovery." />
</p>

## Key Findings

- **Decoupled conditional scoring beats independent reranking under matched budgets.** Holding candidate pools, backbone architecture (`mean` pooling), and training steps (2,630 steps / 21,040 examples) constant, adaptive dual-head selection (`cond_dual`) outperforms candidate-aligned independent fine-tuning (`ft_indep`, $k=2$) on HotpotQA (+2.27 Para-F1), MuSiQue (+8.56), out-of-distribution 2WikiMultiHopQA (+17.06), and a strictly disjoint 500-item confirmation split (`2Wiki-Confirm`, +16.40; paired cluster bootstrap $p \le 0.003$).
- **Better rankings can still stop prematurely on 4-hop chains.** With out-of-fold error-prefix mining (`errpref`) and sufficiency-head prefix-permutation consistency (`perm`), `cond_dual_errpref_perm` reaches **88.67%** full-chain recall (FCR) at $k=4$ and **96.44%** at $k=5$ on `2Wiki-Confirm` 4-hop *bridge-comparison* items (88.79% / 97.58% on `eval_twowiki`), yet its learned `suff_stop` rule halts early with **0.00%** 4-hop FCR.
- **Same-trajectory conflict gating balances recall and abstention.** Overriding premature stops whenever the next-step peek gain stays high (`joint_conflict_stop`) raises `cond_dual` 4-hop FCR to **68.48% / 66.00%** (`errpref+perm`: 25.76% / 24.00%) while retaining **54.1%–65.3%** rejection on unanswerable MuSiQue items (vs. **0.5%–0.8%** for `errpref` variants using a learned `meta_stopper`).
- **Lightweight encoder vs. prompted 7B self-checking.** On matched `n=150` subsets, 149M `cond_dual` outperforms prompted Qwen2.5-7B-Instruct yes/no self-checking by **+9.2 to +13.3 pp** Para-F1 against best swept thresholds (**+9.9 to +13.4 pp** at fixed $\tau=0.5$) and saves 968–1,981 extra input tokens, with **1.58×–2.54×** lower online `batch_size=1` P50 latency at fixed $\tau=0.5$ (trading lower unanswerable rejection, 68% vs. 96%).
- **Cross-family transfer, pruning & audited recovery.** Gains transfer to both `Qwen2.5-7B-Instruct` and `Meta-Llama-3.1-8B-Instruct` readers. Top-8 coarse-to-fine pruning cuts MuSiQue encoder calls by **38.7%** (74.7 → 45.8) with +0.10 pp same-seed F1. Audited one-shot BM25 recovery logs zero leakage hits across all 6 config pairs under shared `exclude_docs` filtering.

## Headline Closed-Pool Results (`exp-v3`, 3-Seed Means)

| Model Family | Stopping Policy | HotpotQA F1 | MuSiQue-Ans F1 | 2Wiki OOD F1 | 2Wiki-Confirm F1 | Unans. Rej. |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `ft_indep` | Fixed $k=2$ | .8990 | .6690 | .7287 | .7254 | — |
| `modernbert_dual`† | `suff_stop` | .8590 | .6412 | .8414 | .8326 | 64.3% |
| `cond_gain_only`† | Adaptive | .9098 | .7423 | .9106 | .9132 | 3.1% |
| `cond_dual` | `suff_stop` | .9217 | .7545 | .8993 | .8894 | 68.0% |
| `cond_dual` | `joint_conflict_stop` | .9205 | .7667 | **.9307** | **.9355** | 57.1% |
| `cond_dual_errpref` | `joint_conflict_stop` | **.9380** | **.7803** | .9289 | .9139 | 65.3% |
| `cond_dual_errpref_perm` | `suff_stop` | .9330 | .7671 | .8960 | .8727 | 68.9% |
| `cond_dual_errpref_perm` | `joint_conflict_stop` | .9365 | .7735 | .9293 | .9134 | 58.0% |

<sub>† Invoked the dev 15% premature-stop fallback (`cond_gain_only` s1024: 15.67%; `modernbert_dual`: 16.67%–20.67%). Peak answerable F1 with `meta_stopper`: HotpotQA `.9447` (`errpref`, 0.8% unans. rej.) and `.9437` (`errpref+perm`, 0.5% unans. rej.). Source: `results/exp-v3/closed_pool_agg.json`.</sub>

## Quickstart

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Run Unit Tests (CPU-only, <1 s)

```bash
python -m unittest discover -s tests -v
```

All 33 unit tests run immediately without datasets, GPUs, or model weights.

### 3. Reproduce All Figures from Sanitized Summaries

```bash
python scripts/make_figures_front.py
python scripts/make_figures_v3.py
```

Outputs all 8 figures (350 DPI, native 6.30-in print width) to `assets/figures/`.

### 4. Full GPU Training & Evaluation Reproduction

The full `exp-v3` suite (21 fine-tuned checkpoints across 7 families × 3 seeds, coarse-to-fine pruning, Qwen2.5-7B self-checking, online `batch_size=1` latency profiling, cross-family reader evaluation, 360×6 evidence interventions, and audited BM25 recovery) runs on a single **NVIDIA RTX 4090 (24 GB VRAM)** in ~4.9 hours:

```bash
# First edit dataset and local model paths in configs/exp_v3.toml
python scripts/run_exp_v3.py --config configs/exp_v3.toml
```

Exact source and configuration SHA-256 hashes for the reported run are recorded in `results/exp-v3/run_manifest.json`.

## Loading Fine-Tuned Checkpoints (Hugging Face)

All 5 `seed 42` checkpoints from `exp-v3` are published at **https://huggingface.co/zhiwuyazhe-fjr/dual-head-multihop-rag** (root = `cond_dual_s42`; additional variants under `variants/`):

| Repo Path | Checkpoint | Role | Locked `suff_stop` $\tau$ | Locked `joint_conflict_stop` $(\tau_{\mathrm{suff}}, \gamma_{\mathrm{gain}})$ |
| --- | --- | --- | ---: | :---: |
| `/` (root) | `cond_dual_s42` | Default dual-head selector (strongest 4-hop FCR w/ conflict gate) | `0.65` | `(0.10, 0.80)` |
| `variants/cond_dual_errpref_perm_s42` | `cond_dual_errpref_perm_s42` | `+errpref+perm` (lowest 4-hop rank error & flip rate, best MuSiQue ECE) | `0.45` | `(0.15, 0.80)` |
| `variants/cond_dual_errpref_s42` | `cond_dual_errpref_s42` | `+errpref` (peak HotpotQA/MuSiQue F1 & 70.3% unans. rejection) | `0.15` | `(0.15, 0.80)` |
| `variants/cond_dual_perm_s42` | `cond_dual_perm_s42` | `+perm` (best HotpotQA & 2Wiki calibration ECE) | `0.60` | `(0.10, 0.80)` |
| `variants/ft_indep_s42` | `ft_indep_s42` | Independent coarse-pass ranker for Top-8 candidate pruning | — | — |

Load the default root checkpoint directly with the bundled helper API (which guarantees exact candidate-protected packing):

```python
import torch
from src.modeling import load_selector, pack_input

HF_REPO_ID = "zhiwuyazhe-fjr/dual-head-multihop-rag"

model, tokenizer = load_selector(
    HF_REPO_ID,
    mode="dual",
    is_trained_checkpoint=True,
)
model.eval()

question = "Which film has the younger director, Film A or Film B?"
selected = ["Film A was directed by Director A.", "Film B was directed by Director B."]
candidate = "Director A was born in 1988."

encoded = pack_input(question, selected, candidate, tokenizer, max_length=1024)
inputs = {k: torch.tensor([v]) for k, v in encoded.items()}

with torch.no_grad():
    logits = model(**inputs).logits[0]
    gain_prob, suff_prob = torch.sigmoid(logits).tolist()

print(f"marginal gain={gain_prob:.3f}, sufficiency={suff_prob:.3f}")
```

To load any variant checkpoint via `transformers`:

```python
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SUBFOLDER = "variants/cond_dual_errpref_perm_s42"
tokenizer = AutoTokenizer.from_pretrained("zhiwuyazhe-fjr/dual-head-multihop-rag", subfolder=SUBFOLDER)
model = AutoModelForSequenceClassification.from_pretrained("zhiwuyazhe-fjr/dual-head-multihop-rag", subfolder=SUBFOLDER)
```

## Repository Structure

```text
.
├── assets/figures/        # Generated 350-DPI overview & result figures
├── configs/exp_v3.toml    # Exact experiment, split, training & evaluation config
├── results/exp-v3/        # 18 sanitized aggregate result files + SHA-256 manifest
├── scripts/
│   ├── run_exp_v3.py      # End-to-end training, evaluation, reader & recovery runner
│   ├── make_figures_front.py
│   └── make_figures_v3.py
├── src/
│   ├── evidence.py        # Candidate-protected sequence packing
│   ├── pools.py           # Dataset parsers & anti-shortcut 2H+6 supervision builder
│   ├── metrics.py         # Para-F1, FCR, AUROC, four-cell attribution & bootstrap
│   ├── modeling.py        # Checkpoint loading & trajectory-logged greedy selection
│   ├── recovery.py        # Leak-free Okapi BM25 one-shot recovery pipeline
│   └── exp_v3_core.py     # errpref mining, conflict gate, meta-stopper, calibration
├── tests/                 # 33 CPU-only unit & regression tests
├── requirements.txt
└── LICENSE                # Apache License 2.0
```

## License

Released under the [Apache License 2.0](LICENSE). Note that this repository hosts code, tests, configurations, and sanitized aggregate summaries only (no dataset redistributions or raw model weights).
