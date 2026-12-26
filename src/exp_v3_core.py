"""Pure Python/NumPy core algorithms and statistics for exp-v3 mechanistic experiments.

Contains no torch or transformers imports so every component can be unit-tested locally.
"""
from collections import defaultdict
import random
import numpy as np

from src.metrics import full_chain_recall, paired_bootstrap_ci, paragraph_set_f1
from src.pools import closest, examples


def _sigmoid(x):
    x_arr = np.clip(np.asarray(x, dtype=np.float64), -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_arr))


def meta_step_features(steps, i, max_passages=5):
    """Extract 7 observable features at greedy step i (uses step i and peek step i+1)."""
    st = steps[i]
    suff_i = float(st["suff"]) if st.get("suff") is not None else 0.0
    gain_i = float(st["gain"])
    second_i = float(st.get("second_gain", 0.0))
    margin_i = gain_i - second_i

    if i + 1 < len(steps):
        nxt = steps[i + 1]
        next_gain = float(nxt["gain"])
        next_second = float(nxt.get("second_gain", 0.0))
        next_margin = next_gain - next_second
    else:
        next_gain = 0.0
        next_margin = 0.0

    depth_frac = float(i + 1) / float(max(1, max_passages))
    interaction = suff_i * (1.0 - next_gain)
    return np.array(
        [suff_i, gain_i, margin_i, next_gain, next_margin, depth_frac, interaction],
        dtype=np.float64,
    )


def predict_meta_stop(meta_model, steps, i, max_passages=5):
    """Predict stopping probability using a dev-fitted L2 logistic meta-stopper."""
    feats = meta_step_features(steps, i, max_passages=max_passages)
    mean = np.asarray(meta_model["mean"], dtype=np.float64)
    std = np.asarray(meta_model["std"], dtype=np.float64)
    weights = np.asarray(meta_model["weights"], dtype=np.float64)
    bias = float(meta_model["bias"])
    z = (feats - mean) / std
    return float(_sigmoid(np.dot(weights, z) + bias))


def fit_meta_stopper(dev_records, dev_trajs, thresholds, max_premature=0.15, max_passages=5, l2=1.0):
    """Fit L2-regularized logistic regression on observable dev features to predict completeness.

    Uses deterministic Newton-Raphson / IRLS (25 steps, pure NumPy). Calibrates the stopping
    threshold strictly on dev_records under premature_stop_rate <= max_premature.
    """
    xs = []
    ys = []
    for r, tr in zip(dev_records, dev_trajs):
        if not r.get("is_answerable", True):
            continue
        steps = tr["steps"][:max_passages]
        sel = []
        for i, st in enumerate(steps):
            sel.append(st["chosen"])
            xs.append(meta_step_features(steps, i, max_passages=max_passages))
            ys.append(full_chain_recall(sel, r["gold"]))

    X = np.vstack(xs)
    y = np.asarray(ys, dtype=np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xs = (X - mean) / std

    n, d = Xs.shape
    Xb = np.hstack([Xs, np.ones((n, 1), dtype=np.float64)])
    w = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) * float(l2)
    reg[d, d] = 0.0  # Do not regularize bias term.

    for _ in range(25):
        p = _sigmoid(Xb @ w)
        grad = Xb.T @ (p - y) + reg @ w
        wt = np.clip(p * (1.0 - p), 1e-6, None)
        H = (Xb.T * wt) @ Xb + reg + np.eye(d + 1, dtype=np.float64) * 1e-6
        step = np.linalg.solve(H, grad)
        w -= step
        if float(np.max(np.abs(step))) < 1e-6:
            break

    base_model = {
        "feature_names": [
            "suff_i",
            "gain_i",
            "margin_i",
            "next_gain",
            "next_margin",
            "depth_frac",
            "suff_x_1m_next_gain",
        ],
        "mean": mean.tolist(),
        "std": std.tolist(),
        "weights": w[:d].tolist(),
        "bias": float(w[d]),
        "l2": float(l2),
        "n_dev_steps": int(n),
    }

    # Calibrate stopping threshold strictly on dev_records.
    from src.modeling import replay_trajectory

    grid = []
    for th in thresholds:
        cand = {**base_model, "threshold": float(th)}
        f1s, prems, calls_l = [], [], []
        for r, tr in zip(dev_records, dev_trajs):
            rep = replay_trajectory(tr, "meta_stopper", max_passages=max_passages, meta_model=cand)
            if r.get("is_answerable", True):
                f1 = paragraph_set_f1(rep["selected"], r["gold"])
                fcr = full_chain_recall(rep["selected"], r["gold"])
                f1s.append(f1)
                prems.append(float(rep["stopped_affirmatively"] and fcr < 1.0))
                calls_l.append(rep["calls"])
        grid.append({
            "threshold": float(th),
            "dev_f1": float(np.mean(f1s)) if f1s else 0.0,
            "dev_premature": float(np.mean(prems)) if prems else 0.0,
            "dev_avg_calls": float(np.mean(calls_l)) if calls_l else 0.0,
        })

    feasible = [g for g in grid if g["dev_premature"] <= max_premature + 1e-9]
    if feasible:
        best = max(feasible, key=lambda g: (g["dev_f1"], -g["dev_avg_calls"], -g["threshold"]))
        rule = f"max para_f1 subject to premature_stop_rate <= {max_premature:.2f}"
    else:
        best = min(grid, key=lambda g: (g["dev_premature"], -g["dev_f1"], g["dev_avg_calls"]))
        rule = f"min premature_stop_rate (none met <= {max_premature:.2f})"

    meta_model = {**base_model, "threshold": float(best["threshold"]), "selection_rule": rule}
    return meta_model, grid


def calibrate_joint_conflict(
    dev_records,
    dev_trajs,
    suff_thresholds,
    gain_thresholds,
    max_premature=0.15,
    max_passages=5,
):
    """2D dev grid search for joint_conflict_stop (tau_suff, gamma_gain)."""
    from src.modeling import replay_trajectory

    grid = []
    for ts in suff_thresholds:
        for gg in gain_thresholds:
            f1s, prems, calls_l, ovs = [], [], [], []
            for r, tr in zip(dev_records, dev_trajs):
                if not r.get("is_answerable", True):
                    continue
                rep = replay_trajectory(
                    tr,
                    "joint_conflict_stop",
                    threshold=float(ts),
                    gain_threshold=float(gg),
                    max_passages=max_passages,
                )
                f1 = paragraph_set_f1(rep["selected"], r["gold"])
                fcr = full_chain_recall(rep["selected"], r["gold"])
                f1s.append(f1)
                prems.append(float(rep["stopped_affirmatively"] and fcr < 1.0))
                calls_l.append(rep["calls"])
                ovs.append(rep.get("conflict_overrides", 0))
            grid.append({
                "tau_suff": float(ts),
                "gamma_gain": float(gg),
                "dev_f1": float(np.mean(f1s)) if f1s else 0.0,
                "dev_premature": float(np.mean(prems)) if prems else 0.0,
                "dev_avg_calls": float(np.mean(calls_l)) if calls_l else 0.0,
                "dev_avg_overrides": float(np.mean(ovs)) if ovs else 0.0,
            })

    feasible = [g for g in grid if g["dev_premature"] <= max_premature + 1e-9]
    if feasible:
        best = max(feasible, key=lambda g: (g["dev_f1"], -g["dev_avg_calls"], -g["tau_suff"], g["gamma_gain"]))
        rule = f"max para_f1 subject to premature_stop_rate <= {max_premature:.2f}"
    else:
        best = min(grid, key=lambda g: (g["dev_premature"], -g["dev_f1"], g["dev_avg_calls"]))
        rule = f"min premature_stop_rate (none met <= {max_premature:.2f})"
    return float(best["tau_suff"]), float(best["gamma_gain"]), rule, grid


def oracle_stop_trajectory(record, traj, max_passages=5):
    """Analysis-only oracle stopping point on a fixed greedy trajectory.

    Returns the earliest step achieving full_chain_recall == 1.0, or if unreachable
    within max_passages, the step maximizing paragraph-set F1 (earliest on ties).
    """
    steps = traj["steps"][:max_passages]
    gold = record["gold"]
    sel = []
    best_idx = 0
    best_f1 = -1.0
    best_fcr = 0.0
    for i, st in enumerate(steps):
        sel.append(st["chosen"])
        fcr = full_chain_recall(sel, gold)
        f1 = paragraph_set_f1(sel, gold)
        if fcr >= 1.0:
            return {
                "step_idx": i,
                "k": i + 1,
                "selected": list(sel),
                "para_f1": float(f1),
                "full_chain_recall": 1.0,
            }
        if f1 > best_f1:
            best_f1 = f1
            best_fcr = fcr
            best_idx = i
    return {
        "step_idx": best_idx,
        "k": best_idx + 1,
        "selected": [s["chosen"] for s in steps[:best_idx + 1]],
        "para_f1": float(best_f1 if best_f1 >= 0.0 else 0.0),
        "full_chain_recall": float(best_fcr),
    }


def _summarize_attribution_group(pairs_rec_traj, replay_fn, max_passages):
    n = len(pairs_rec_traj)
    if n == 0:
        return {"n": 0}
    fixed_f1 = {str(k): [] for k in range(1, max_passages + 1)}
    fixed_fcr = {str(k): [] for k in range(1, max_passages + 1)}
    pol_f1, pol_fcr, pol_depth, prem_flags = [], [], [], []
    recov_prem, unrec_fail = [], []
    regret_f1, regret_fcr = [], []
    missing_hist = {"1": 0, "2": 0, "3+": 0}

    for r, tr in pairs_rec_traj:
        gold = r["gold"]
        steps = tr["steps"][:max_passages]
        # Fixed-depth metrics on the exact same trajectory.
        sel_k = []
        for k in range(1, max_passages + 1):
            if k <= len(steps):
                sel_k.append(steps[k - 1]["chosen"])
            fixed_f1[str(k)].append(paragraph_set_f1(sel_k, gold))
            fixed_fcr[str(k)].append(full_chain_recall(sel_k, gold))

        reachable = full_chain_recall([s["chosen"] for s in steps], gold) >= 1.0
        orc = oracle_stop_trajectory(r, tr, max_passages=max_passages)
        rep = replay_fn(tr)
        f1 = paragraph_set_f1(rep["selected"], gold)
        fcr = full_chain_recall(rep["selected"], gold)
        is_prem = bool(rep["stopped_affirmatively"] and fcr < 1.0)

        pol_f1.append(f1)
        pol_fcr.append(fcr)
        pol_depth.append(len(rep["selected"]))
        prem_flags.append(float(is_prem))
        recov_prem.append(float(is_prem and reachable))
        unrec_fail.append(float(not reachable))
        regret_f1.append(orc["para_f1"] - f1)
        regret_fcr.append(orc["full_chain_recall"] - fcr)

        if is_prem:
            n_miss = len(set(gold) - set(rep["selected"]))
            if n_miss == 1:
                missing_hist["1"] += 1
            elif n_miss == 2:
                missing_hist["2"] += 1
            elif n_miss >= 3:
                missing_hist["3+"] += 1

    return {
        "n": n,
        "fixed_k_para_f1": {k: float(np.mean(v)) for k, v in fixed_f1.items()},
        "fixed_k_fcr": {k: float(np.mean(v)) for k, v in fixed_fcr.items()},
        "policy_para_f1": float(np.mean(pol_f1)),
        "policy_fcr": float(np.mean(pol_fcr)),
        "policy_avg_depth": float(np.mean(pol_depth)),
        "premature_stop_rate": float(np.mean(prem_flags)),
        "recoverable_premature_stop_rate": float(np.mean(recov_prem)),
        "unrecoverable_ranking_failure_rate": float(np.mean(unrec_fail)),
        "stopping_regret_f1": float(np.mean(regret_f1)),
        "stopping_regret_fcr": float(np.mean(regret_fcr)),
        "missing_at_premature_stop_hist": missing_hist,
    }


def compute_stopping_attribution(records, trajs, replay_fn, max_passages=5):
    """Separate ranking failures from stopping failures overall and by hop count."""
    ans_pairs = [(r, tr) for r, tr in zip(records, trajs) if r.get("is_answerable", True)]
    by_hop = defaultdict(list)
    for r, tr in ans_pairs:
        by_hop[str(r["hops"])].append((r, tr))
    return {
        "overall": _summarize_attribution_group(ans_pairs, replay_fn, max_passages),
        "by_hop": {h: _summarize_attribution_group(grp, replay_fn, max_passages) for h, grp in sorted(by_hop.items())},
    }


def compute_calibration_metrics(y_true, y_prob, n_bins=10):
    """Compute Brier score, ECE, and equal-width reliability diagram bins."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.clip(np.asarray(y_prob, dtype=np.float64), 0.0, 1.0)
    n = len(yt)
    if n == 0:
        return {"brier_score": 0.0, "ece": 0.0, "n": 0, "bins": []}
    brier = float(np.mean((yp - yt) ** 2))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins = []
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        if b < n_bins - 1:
            mask = (yp >= lo) & (yp < hi)
        else:
            mask = (yp >= lo) & (yp <= hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            mp = float(np.mean(yp[mask]))
            mt = float(np.mean(yt[mask]))
            ece += (cnt / n) * abs(mp - mt)
        else:
            mp = None
            mt = None
        bins.append({
            "bin_low": lo,
            "bin_high": hi,
            "count": cnt,
            "mean_pred": mp,
            "mean_true": mt,
        })
    return {"brier_score": brier, "ece": float(ece), "n": int(n), "bins": bins}


def permute_prefix_indices(pref, rng):
    """Return a guaranteed-different permutation of pref when len(pref) >= 2."""
    p = list(pref)
    if len(p) < 2:
        return p
    if len(p) == 2:
        return [p[1], p[0]]
    perm = list(p)
    for _ in range(32):
        rng.shuffle(perm)
        if perm != p:
            return perm
    # Deterministic cyclic shift fallback.
    return p[1:] + p[:1]


def build_errpref_examples(r, oof_traj, seed, max_passages=5):
    """Build budget-matched training examples substituting real OOF model error prefixes.

    Starts from base = examples(r, seed) (exact length 2*H + 6) and replaces up to three
    synthetic slots with real out-of-fold trajectory states produced by a fold model that
    never trained on record r. Guarantees identical total length, length <= max_passages,
    preserved (length, suff) anti-shortcut balance on slot 3, no duplicate (prefix, cand)
    pairs, and strictly unique indices inside every non-duplicate prefix.
    """
    h = len(r["gold"])
    if h + 1 > max_passages:
        raise ValueError(f"Record hops+1 ({h + 1}) exceeds max_passages ({max_passages})")
    base = list(examples(r, seed))
    if not oof_traj or not oof_traj.get("steps"):
        return base

    gold_set = set(r["gold"])
    idx_h_neg = 2 * h
    idx_h1_pos = 2 * h + 2
    idx_h1_neg = 2 * h + 4
    seen_pairs = {(tuple(p), int(c)) for p, c, _, _ in base}

    steps = oof_traj["steps"][:max_passages]
    cum = []
    sel = []
    for st in steps:
        sel.append(int(st["chosen"]))
        if len(sel) != len(set(sel)):
            break
        cum.append((list(sel), float(st["gain"]), float(st["suff"]) if st.get("suff") is not None else 0.0))

    # Slot 1 (2*H): highest-suff incomplete OOF state with 2 <= len <= max_passages -> suff=0.
    inc_states = [x for x in cum if 2 <= len(x[0]) <= max_passages and not gold_set.issubset(x[0])]
    if inc_states and idx_h_neg < len(base):
        for best_sel, _, _ in sorted(inc_states, key=lambda x: x[2], reverse=True):
            cand = best_sel[-1]
            pref = best_sel[:-1]
            key = (tuple(pref), int(cand))
            if len(pref) == len(set(pref)) and cand not in pref and key not in seen_pairs:
                seen_pairs.discard((tuple(base[idx_h_neg][0]), int(base[idx_h_neg][1])))
                base[idx_h_neg] = (pref, cand, int(cand in gold_set), 0)
                seen_pairs.add(key)
                break

    # Slot 2 (2*H+2): real OOF noisy-complete state with H < len <= max_passages -> suff=1.
    noisy_comp = [x for x in cum if h < len(x[0]) <= max_passages and gold_set.issubset(x[0])]
    if noisy_comp and idx_h1_pos < len(base):
        for sel_c, _, _ in noisy_comp:
            cand = sel_c[-1]
            pref = sel_c[:-1]
            key = (tuple(pref), int(cand))
            if len(pref) == len(set(pref)) and cand not in pref and key not in seen_pairs:
                gain_val = int(cand in gold_set and not gold_set.issubset(pref))
                seen_pairs.discard((tuple(base[idx_h1_pos][0]), int(base[idx_h1_pos][1])))
                base[idx_h1_pos] = (pref, cand, gain_val, 1)
                seen_pairs.add(key)
                break

    # Slot 3 (2*H+4): preserve exact length H+1 (<= max_passages), gain=1, suff=0 anti-shortcut slot.
    if (h + 1) <= max_passages and idx_h1_neg < len(base):
        cand_h_inc = [x for x in cum if len(x[0]) == h and not gold_set.issubset(x[0])]
        rng = random.Random(f"errpref-{r['id']}-{seed}")
        rng.shuffle(cand_h_inc)
        replaced = False
        for sel_i, _, _ in cand_h_inc:
            if len(sel_i) != len(set(sel_i)):
                continue
            for g_rem in sorted(gold_set - set(sel_i)):
                if gold_set.issubset(set(sel_i) | {g_rem}):
                    continue  # Must remain incomplete (suff=0) to preserve length-(H+1) balance.
                key = (tuple(sel_i), int(g_rem))
                if key not in seen_pairs:
                    seen_pairs.discard((tuple(base[idx_h1_neg][0]), int(base[idx_h1_neg][1])))
                    base[idx_h1_neg] = (list(sel_i), int(g_rem), 1, 0)
                    seen_pairs.add(key)
                    replaced = True
                    break
            if replaced:
                break

    return base


def build_counterfactual_interventions(records, dual_trajs, dual_tau, max_passages=5, seed=42):
    """Build 6 paired evidence text lists per record for counterfactual reader attribution."""
    from src.modeling import replay_trajectory

    out = []
    for r, tr in zip(records, dual_trajs):
        docs = r["docs"]
        gold = list(r["gold"])
        gold_set = set(gold)
        rep_early = replay_trajectory(tr, "suff_stop", threshold=dual_tau, max_passages=max_passages)
        rep_cont = replay_trajectory(tr, "fixed", fixed_k=max_passages, max_passages=max_passages)

        rng = random.Random(f"cf-{r['id']}-{seed}")
        drop_g = rng.choice(gold) if gold else None
        gold_minus_one = [i for i in gold if i != drop_g] if drop_g is not None else list(gold)
        gold_swapped = list(gold)
        others = sorted(set(range(len(docs))) - gold_set)
        if drop_g is not None and others:
            dist = closest(docs, drop_g, others)
            pos = gold_swapped.index(drop_g)
            gold_swapped[pos] = dist

        out.append({
            "id": str(r["id"]),
            "cluster_id": str(r["cluster_id"]),
            "hops": int(r["hops"]),
            "kind": str(r.get("kind", "")),
            "early_stopped_aff": bool(rep_early["stopped_affirmatively"]),
            "early_complete": bool(full_chain_recall(rep_early["selected"], gold) >= 1.0),
            "cont_complete": bool(full_chain_recall(rep_cont["selected"], gold) >= 1.0),
            "dropped_gold_idx": int(drop_g) if drop_g is not None else None,
            "evidence": {
                "no_evidence": [],
                "dual_early_stop": [docs[i] for i in rep_early["selected"]],
                "dual_continued_k5": [docs[i] for i in rep_cont["selected"]],
                "gold_full": [docs[i] for i in gold],
                "gold_minus_one": [docs[i] for i in gold_minus_one],
                "gold_swapped_distractor": [docs[i] for i in gold_swapped],
            },
        })
    return out


def compute_intervention_flips(base_ems, alt_ems):
    """Compute paired EM delta and wrong<->right transition counts."""
    a = np.asarray(base_ems, dtype=float) >= 1.0
    b = np.asarray(alt_ems, dtype=float) >= 1.0
    if len(a) != len(b):
        raise ValueError("base_ems and alt_ems must have equal length")
    n = len(a)
    if n == 0:
        return {"n": 0}
    w2r = int(np.sum((~a) & b))
    r2w = int(np.sum(a & (~b)))
    br = int(np.sum(a & b))
    bw = int(np.sum((~a) & (~b)))
    base_em = float(np.mean(a))
    alt_em = float(np.mean(b))
    return {
        "n": n,
        "base_em": base_em,
        "alt_em": alt_em,
        "em_delta": alt_em - base_em,
        "wrong_to_right": w2r,
        "right_to_wrong": r2w,
        "both_right": br,
        "both_wrong": bw,
        "w2r_rate": w2r / n,
        "r2w_rate": r2w / n,
    }


def multi_seed_paired_bootstrap(per_seed_vals_a, per_seed_vals_b, cluster_ids, n_resamples=2000, seed=42):
    """Compute per-seed paired bootstrap CIs and 3-seed-averaged per-question CI."""
    if len(per_seed_vals_a) != len(per_seed_vals_b) or not per_seed_vals_a:
        raise ValueError("per_seed_vals_a and per_seed_vals_b must be non-empty and match in seed count")
    per_seed = []
    arr_a = []
    arr_b = []
    seeds_pos = 0
    for si, (va, vb) in enumerate(zip(per_seed_vals_a, per_seed_vals_b)):
        ci = paired_bootstrap_ci(va, vb, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed + si)
        per_seed.append(ci)
        if ci["diff_mean"] > 0.0:
            seeds_pos += 1
        arr_a.append(np.asarray(va, dtype=np.float64))
        arr_b.append(np.asarray(vb, dtype=np.float64))
    mean_a = np.mean(np.vstack(arr_a), axis=0)
    mean_b = np.mean(np.vstack(arr_b), axis=0)
    agg = paired_bootstrap_ci(mean_a, mean_b, cluster_ids=cluster_ids, n_resamples=n_resamples, seed=seed)
    return {
        "seed_avg_ci": agg,
        "per_seed_cis": per_seed,
        "seeds_positive": int(seeds_pos),
        "n_seeds": int(len(per_seed)),
    }


def five_stage_recovery_funnel(
    rec_entries,
    trigger_flags,
    reader_em_by_id=None,
    use_oracle=False,
    after_fcr_key="after_fcr",
    init_fcr_key="init_fcr",
    sel_removed_key="after_selected_removed_gold",
    bm25_hit_key="bm25_hit_removed_gold",
):
    """Compute 5-stage recovery funnel: trigger -> hit -> selected gold -> complete -> EM.

    Gates retrieval hit strictly on trigger_flags so untriggered queries record 0 hit,
    uses policy-specific bm25_hit_key, and gates reader EM strictly on answerability so
    paired unanswerable items sharing an ID never inherit answerable EM.
    """
    groups = defaultdict(list)
    for e, trg in zip(rec_entries, trigger_flags):
        st = e["recovery_status"]
        groups[st].append((e, bool(trg)))
        if e.get("is_answerable", True):
            groups["answerable_all"].append((e, bool(trg)))

    out = {}
    for gname, items in sorted(groups.items()):
        n = len(items)
        if n == 0:
            continue
        trig_l, bm_l, sel_l, comp_l, em_l = [], [], [], [], []
        for e, trg in items:
            trig_l.append(float(trg))
            if use_oracle:
                bm_hit = bool(trg and e["recovery_status"] == "recoverable_missing")
                sel_hit = bool(trg and e.get("orc_selected_removed_gold", False))
                fcr = float(e["orc_fcr"] if trg else e[init_fcr_key])
            else:
                bm_hit = bool(trg and e.get(bm25_hit_key, False))
                sel_hit = bool(trg and e.get(sel_removed_key, False))
                fcr = float(e[after_fcr_key] if trg else e[init_fcr_key])
            bm_l.append(float(bm_hit))
            sel_l.append(float(sel_hit))
            comp_l.append(float(fcr >= 1.0))
            if e.get("is_answerable", True) and reader_em_by_id is not None and e["id"] in reader_em_by_id:
                em_l.append(float(reader_em_by_id[e["id"]]))
        out[gname] = {
            "n": n,
            "triggered_rate": float(np.mean(trig_l)),
            "bm25_hit_rate": float(np.mean(bm_l)) if gname == "recoverable_missing" else None,
            "selected_removed_gold_rate": float(np.mean(sel_l)) if gname == "recoverable_missing" else None,
            "full_chain_complete_rate": float(np.mean(comp_l)) if gname != "unrecoverable" else None,
            "reader_em_rate": float(np.mean(em_l)) if em_l else None,
        }
    return out
