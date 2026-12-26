"""Pure Python/NumPy evaluation metrics for multi-hop RAG evidence selection and QA."""
from collections import Counter
import re
import string
import numpy as np


def normalize_answer(s):
    """Standard SQuAD / HotpotQA answer normalization."""
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    return white_space_fix(remove_articles(remove_punc(str(s).lower())))


def _single_token_f1(pred, gold):
    pred_toks = normalize_answer(pred).split()
    gold_toks = normalize_answer(gold).split()
    if not gold_toks and not pred_toks:
        return 1.0
    if not gold_toks or not pred_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(gold_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(gold_toks)
    return 2 * prec * rec / (prec + rec)


def exact_match(pred, gold_answers):
    """Max exact match across a list of reference answers."""
    if isinstance(gold_answers, str):
        gold_answers = [gold_answers]
    np_ = normalize_answer(pred)
    return float(any(np_ == normalize_answer(g) for g in gold_answers))


def token_f1(pred, gold_answers):
    """Max token F1 across a list of reference answers."""
    if isinstance(gold_answers, str):
        gold_answers = [gold_answers]
    if not gold_answers:
        return 0.0
    return float(max(_single_token_f1(pred, g) for g in gold_answers))


def paragraph_set_f1(pred_ids, gold_ids):
    """Paragraph-level set F1 (NOT official HotpotQA sentence-level Supporting Facts F1)."""
    p = set(pred_ids)
    g = set(gold_ids)
    if not p and not g:
        return 1.0
    if not p or not g:
        return 0.0
    hit = len(p & g)
    if hit == 0:
        return 0.0
    prec = hit / len(p)
    rec = hit / len(g)
    return 2 * prec * rec / (prec + rec)


def full_chain_recall(pred_ids, gold_ids):
    """1.0 iff all annotated supporting paragraphs are included in pred_ids."""
    g = set(gold_ids)
    if not g:
        return 0.0
    return float(g.issubset(set(pred_ids)))


def binary_f1(y_true, y_pred):
    """Binary F1, precision, and recall."""
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_pred, dtype=int)
    tp = int(np.sum((yt == 1) & (yp == 1)))
    fp = int(np.sum((yt == 0) & (yp == 1)))
    fn = int(np.sum((yt == 1) & (yp == 0)))
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return {"f1": f1, "precision": prec, "recall": rec, "tp": tp, "fp": fp, "fn": fn}


def compute_auroc(y_true, y_score):
    """Exact AUROC via average-rank Mann-Whitney U statistic (handles ties)."""
    yt = np.asarray(y_true, dtype=int)
    ys = np.asarray(y_score, dtype=float)
    n_pos = int(np.sum(yt == 1))
    n_neg = int(np.sum(yt == 0))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(ys, kind="mergesort")
    sorted_s = ys[order]
    ranks = np.empty(len(ys), dtype=float)
    i = 0
    while i < len(sorted_s):
        j = i
        while j + 1 < len(sorted_s) and sorted_s[j + 1] == sorted_s[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i:j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[yt == 1]))
    return (sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def paired_bootstrap_ci(vals_a, vals_b, cluster_ids=None, n_resamples=1000, seed=42):
    """Clustered paired bootstrap 95% CI for mean(vals_a - vals_b)."""
    a = np.asarray(vals_a, dtype=float)
    b = np.asarray(vals_b, dtype=float)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Paired arrays must be non-empty and equal length")
    diffs = a - b
    obs_diff = float(np.mean(diffs))
    if cluster_ids is None:
        cluster_sums = diffs
        cluster_cnts = np.ones(len(diffs), dtype=float)
    else:
        buckets = {}
        for d, cid in zip(diffs, cluster_ids):
            if cid not in buckets:
                buckets[cid] = [0.0, 0]
            buckets[cid][0] += float(d)
            buckets[cid][1] += 1
        cluster_sums = np.array([v[0] for v in buckets.values()], dtype=float)
        cluster_cnts = np.array([v[1] for v in buckets.values()], dtype=float)
    n_clusters = len(cluster_sums)
    rng = np.random.default_rng(seed)
    boot = np.empty(n_resamples, dtype=float)
    for k in range(n_resamples):
        idx = rng.integers(0, n_clusters, size=n_clusters)
        boot[k] = float(np.sum(cluster_sums[idx]) / np.sum(cluster_cnts[idx]))
    ci_low, ci_high = np.percentile(boot, [2.5, 97.5])
    # Finite-resample corrected two-sided tail probability from percentile bootstrap.
    cnt_le = int(np.sum(boot <= 0.0))
    cnt_ge = int(np.sum(boot >= 0.0))
    p_le = (cnt_le + 1) / (n_resamples + 1)
    p_ge = (cnt_ge + 1) / (n_resamples + 1)
    p_val = float(min(1.0, 2.0 * min(p_le, p_ge)))
    return {
        "diff_mean": obs_diff,
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "p_value": p_val,
        "tail_count": int(min(cnt_le, cnt_ge)),
        "n_items": int(len(diffs)),
        "n_clusters": int(n_clusters),
        "n_resamples": int(n_resamples),
    }


def four_cell_decomposition(items):
    """Count (complete & correct, complete & wrong, incomplete & correct, incomplete & wrong).

    Each item is a dict with truthy 'complete' (full annotated chain) and 'correct' (EM == 1).
    """
    cc = cw = ic = iw = 0
    for it in items:
        comp = bool(it["complete"])
        corr = bool(it["correct"])
        if comp and corr:
            cc += 1
        elif comp and not corr:
            cw += 1
        elif not comp and corr:
            ic += 1
        else:
            iw += 1
    total = len(items)
    return {
        "total": total,
        "complete_correct": cc,
        "complete_wrong": cw,
        "incomplete_correct": ic,
        "incomplete_wrong": iw,
        "complete_correct_rate": cc / total if total else 0.0,
        "complete_wrong_rate": cw / total if total else 0.0,
        "incomplete_correct_rate": ic / total if total else 0.0,
        "incomplete_wrong_rate": iw / total if total else 0.0,
    }


def percentile_summary(values):
    """Mean, median (P50), and P95 summary."""
    arr = np.asarray(values, dtype=float)
    if len(arr) == 0:
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "n": 0}
    return {
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p95": float(np.percentile(arr, 95)),
        "n": int(len(arr)),
    }
