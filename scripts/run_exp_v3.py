"""Formal exp-v3 experiment pipeline (Option B: Full Top-Venue Mechanistic Package).

Runs strictly on the remote RTX 4090 GPU server. Local execution is limited to pure-Python
helpers and unit tests. Never touches results/exp-v2/ or papers/.

Subcommands:
  prepare, overfit, oof_prefixes, train, eval_closed, eval_recovery,
  eval_pruning, eval_reader, eval_llm_selfcheck, eval_reader2, summarize, all
"""
import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import tomllib

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.exp_v3_core import (
    build_counterfactual_interventions,
    build_errpref_examples,
    calibrate_joint_conflict,
    compute_calibration_metrics,
    compute_intervention_flips,
    compute_stopping_attribution,
    fit_meta_stopper,
    five_stage_recovery_funnel,
    multi_seed_paired_bootstrap,
    permute_prefix_indices,
)
from src.metrics import (
    binary_f1,
    compute_auroc,
    exact_match,
    four_cell_decomposition,
    full_chain_recall,
    paired_bootstrap_ci,
    paragraph_set_f1,
    percentile_summary,
    token_f1,
)
from src.modeling import (
    format_selected,
    load_selector,
    pack_input,
    replay_trajectory,
    run_closed_pool_batch,
    run_closed_pool_record,
    score_pairs,
)
from src.pools import examples, indep_examples, norm, pairs, parse, rows, sample_stratified, split_summary
from src.recovery import build_split_corpus_with_titles, extract_title, make_recovery_records


ALL_FAMILIES = [
    ("ft_indep", "indep", False),
    ("cond_gain_only", "cond_gain", False),
    ("cond_dual", "cond_dual", False),
    ("modernbert_dual", "cond_dual", True),
    ("cond_dual_errpref", "cond_dual", False),
    ("cond_dual_perm", "cond_dual", False),
    ("cond_dual_errpref_perm", "cond_dual", False),
]
FAMILY_MODE_LOAD = {
    "ft_indep": "indep",
    "cond_gain_only": "gain_only",
    "cond_dual": "dual",
    "modernbert_dual": "dual",
    "cond_dual_errpref": "dual",
    "cond_dual_perm": "dual",
    "cond_dual_errpref_perm": "dual",
}
EVAL_SPLITS = ("eval_hotpot", "eval_musique_ans", "eval_twowiki", "eval_twowiki_confirm")
ALL_SPLIT_NAMES = (
    "dev_hotpot",
    "dev_musique",
    "eval_hotpot",
    "eval_musique_ans",
    "eval_musique_unans",
    "eval_twowiki",
    "eval_twowiki_confirm",
)
MAX_EXPORT_BYTES = 2 * 1024 * 1024


def _set_all_seeds(seed):
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _source_digests(cfg_path=None):
    """LF-normalized SHA-256 digests of the ACTUAL active config and all exp-v3 code."""
    active_cfg = Path(cfg_path) if cfg_path is not None else (ROOT / "configs/exp_v3.toml")
    out = {}
    if active_cfg.is_file():
        out["active_config"] = _sha256_bytes(active_cfg.read_bytes().replace(b"\r\n", b"\n"))
    for rel in (
        "src/evidence.py",
        "src/pools.py",
        "src/metrics.py",
        "src/modeling.py",
        "src/recovery.py",
        "src/exp_v3_core.py",
        "scripts/run_exp_v3.py",
    ):
        p = ROOT / rel
        if p.is_file():
            out[rel] = _sha256_bytes(p.read_bytes().replace(b"\r\n", b"\n"))
    return out


def _splits_sha(out):
    """Hash ALL sorted split JSONL files (names + bytes) plus summary.json (fixes #5)."""
    sdir = Path(out) / "splits"
    if not sdir.is_dir():
        return None
    h = hashlib.sha256()
    files = sorted(p for p in sdir.iterdir() if p.is_file() and (p.suffix == ".jsonl" or p.name == "summary.json"))
    if not files:
        return None
    for p in files:
        h.update(p.name.encode("utf-8"))
        h.update(b"\0")
        h.update(_sha256_file(p).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def _guard_remote(run_dir):
    p = Path(run_dir).resolve()
    if os.name == "nt" or not str(p).startswith("/"):
        raise RuntimeError(f"Refusing to run real-data experiment outside remote Linux host: {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p


def _load_cfg(cfg_path):
    return tomllib.loads(Path(cfg_path).read_text(encoding="utf-8"))


def _write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def _read_jsonl(path):
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def _write_jsonl(path, items):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def _verify_cache_meta(meta_path, expected, label):
    if not Path(meta_path).is_file():
        raise RuntimeError(
            f"Cached artifact '{label}' lacks {meta_path}. Use --force or a fresh --run-dir."
        )
    got = json.loads(Path(meta_path).read_text(encoding="utf-8"))
    for k, v in expected.items():
        if got.get(k) != v:
            raise RuntimeError(
                f"Stale cached artifact '{label}': mismatch on {k}. Use --force or a fresh --run-dir."
            )


def _is_valid_hf_dir(path):
    """Verify config.json exists AND all sharded weights listed in index.json exist (>0 bytes)."""
    p = Path(path)
    if not p.is_dir() or not (p / "config.json").is_file():
        return False
    for idx_name in ("model.safetensors.index.json", "pytorch_model.bin.index.json"):
        idx_path = p / idx_name
        if idx_path.is_file():
            try:
                wmap = json.loads(idx_path.read_text(encoding="utf-8")).get("weight_map") or {}
                if not wmap:
                    return False
                for shard in set(wmap.values()):
                    sp = p / shard
                    if not sp.is_file() or sp.stat().st_size == 0:
                        return False
                return True
            except Exception:
                return False
    return any(w.stat().st_size > 0 for w in list(p.glob("*.safetensors")) + list(p.glob("pytorch_model*.bin")))


def _resolve_reader2_candidates(mcfg):
    """Return ordered list of valid local 2nd-family reader candidates (primary, then fallback)."""
    cands = []
    p1 = Path(mcfg["reader2_local_path"])
    if _is_valid_hf_dir(p1):
        cands.append((p1, mcfg["reader2"], False))
    fb_path = mcfg.get("reader2_fallback_local_path")
    if fb_path:
        p2 = Path(fb_path)
        if _is_valid_hf_dir(p2):
            cands.append((p2, mcfg.get("reader2_fallback", str(p2)), True))
    return cands


def _cf_is_complete(c, cname):
    """Exact completeness label for each counterfactual intervention condition (fixes H3)."""
    if cname == "dual_early_stop":
        return float(bool(c["early_complete"]))
    if cname == "dual_continued_k5":
        return float(bool(c["cont_complete"]))
    if cname == "gold_full":
        return 1.0
    if cname in ("no_evidence", "gold_minus_one", "gold_swapped_distractor"):
        return 0.0
    raise ValueError(f"Unknown counterfactual condition: {cname}")


def _build_protected_prompt_generic(tok, sys_prompt, user_prefix, user_suffix, sel_texts, max_context_tokens):
    """Protect template, system prompt, question, and cue; truncate evidence only with hard cap."""
    ctx = "\n\n".join(f"[{i+1}] {t}" for i, t in enumerate(sel_texts))
    user_full = f"{user_prefix}{ctx}{user_suffix}"
    prompt_full = tok.apply_chat_template(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_full}],
        tokenize=False,
        add_generation_prompt=True,
    )
    full_ids = tok.encode(prompt_full, add_special_tokens=False)
    if len(full_ids) <= max_context_tokens:
        return prompt_full, len(full_ids), False

    user_empty = f"{user_prefix}{user_suffix}"
    prompt_empty = tok.apply_chat_template(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_empty}],
        tokenize=False,
        add_generation_prompt=True,
    )
    base_len = len(tok.encode(prompt_empty, add_special_tokens=False))
    room = max(0, max_context_tokens - base_len)
    ctx_ids = tok.encode(ctx, add_special_tokens=False)
    ctx_kept = tok.decode(ctx_ids[:room], skip_special_tokens=True)
    user_trunc = f"{user_prefix}{ctx_kept}{user_suffix}"
    prompt_trunc = tok.apply_chat_template(
        [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_trunc}],
        tokenize=False,
        add_generation_prompt=True,
    )
    trunc_len = len(tok.encode(prompt_trunc, add_special_tokens=False))
    while trunc_len > max_context_tokens and room > 0:
        step = max(1, trunc_len - max_context_tokens)
        room = max(0, room - step)
        ctx_kept = tok.decode(ctx_ids[:room], skip_special_tokens=True)
        user_trunc = f"{user_prefix}{ctx_kept}{user_suffix}"
        prompt_trunc = tok.apply_chat_template(
            [{"role": "system", "content": sys_prompt}, {"role": "user", "content": user_trunc}],
            tokenize=False,
            add_generation_prompt=True,
        )
        trunc_len = len(tok.encode(prompt_trunc, add_special_tokens=False))
    if base_len <= max_context_tokens and trunc_len > max_context_tokens:
        raise AssertionError(
            f"Protected prompt exceeded max_context_tokens: {trunc_len} > {max_context_tokens}"
        )
    return prompt_trunc, trunc_len, True


def _build_protected_prompt(tok, sys_prompt, question, sel_texts, max_context_tokens):
    return _build_protected_prompt_generic(
        tok, sys_prompt,
        "Evidence passages:\n",
        f"\n\nQuestion: {question}\nShort answer:",
        sel_texts, max_context_tokens,
    )


def _build_protected_selfcheck_prompt(tok, sc_sys, question, sel_texts, max_context_tokens):
    return _build_protected_prompt_generic(
        tok, sc_sys,
        "Evidence passages:\n",
        f"\n\nQuestion: {question}\nAre these passages sufficient to answer the question? Answer YES or NO:",
        sel_texts, max_context_tokens,
    )


def _paired_suff_threshold_metrics(per_item, thr):
    if not per_item:
        return {"threshold": thr, "paired_both_correct": 0.0, "suff_f1": 0.0, "suff_prec": 0.0, "suff_rec": 0.0}
    pos = np.array([x["pos_suff"] for x in per_item], dtype=float)
    neg = np.array([x["neg_suff"] for x in per_item], dtype=float)
    both_ok = float(np.mean((pos >= thr) & (neg < thr)))
    y_true = np.concatenate([np.ones(len(pos), dtype=int), np.zeros(len(neg), dtype=int)])
    y_pred = np.concatenate([(pos >= thr).astype(int), (neg >= thr).astype(int)])
    bf = binary_f1(y_true, y_pred)
    return {
        "threshold": float(thr),
        "paired_both_correct": both_ok,
        "suff_f1": float(bf["f1"]),
        "suff_prec": float(bf["precision"]),
        "suff_rec": float(bf["recall"]),
    }


def _strip_per_item(d):
    return {k: v for k, v in d.items() if k != "per_item"}


def _encode_item(record, pref, cand, g, s, tok, max_length):
    p_text = format_selected(record["docs"], pref) if pref else ""
    ids, (dp, dc) = pack_input(record["q"], p_text, record["docs"][cand], tok, max_length)
    return {
        "ids": ids, "gain": float(g), "suff": float(s),
        "record": record, "pref": list(pref), "cand": int(cand), "dp": dp, "dc": dc,
    }


def _prepare_training_items(records, tok, family, seed, max_length, oof_map=None, max_passages=5):
    """Prepare training examples matching exp-v2 budget exactly for every family."""
    items = []
    tp_c = tc_c = 0
    for r in records:
        rid = str(r["id"])
        if family == "ft_indep":
            exs = indep_examples(r, seed)
        elif family in ("cond_dual_errpref", "cond_dual_errpref_perm"):
            if oof_map is None or rid not in oof_map:
                raise KeyError(f"Missing OOF trajectory for training record {rid}")
            exs = build_errpref_examples(r, oof_map[rid], seed, max_passages=max_passages)
        else:
            exs = examples(r, seed)
        for pref, cand, g, s in exs:
            it = _encode_item(r, pref, cand, g, s, tok, max_length)
            if it["dp"] > 0:
                tp_c += 1
            if it["dc"] > 0:
                tc_c += 1
            items.append(it)
    return items, tp_c, tc_c


def _make_length_batches(items, batch_size, rng):
    order = list(range(len(items)))
    rng.shuffle(order)
    pool_size = batch_size * 16
    batches = []
    for start in range(0, len(order), pool_size):
        chunk = order[start:start + pool_size]
        chunk.sort(key=lambda i: len(items[i]["ids"]))
        for j in range(0, len(chunk), batch_size):
            batches.append(chunk[j:j + batch_size])
    rng.shuffle(batches)
    return batches


def _pad_batch(id_lists, pad_id, device="cuda"):
    import torch

    max_l = max(len(x) for x in id_lists)
    input_ids = torch.full((len(id_lists), max_l), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(id_lists), max_l), dtype=torch.long)
    for row_i, seq in enumerate(id_lists):
        input_ids[row_i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
        attn_mask[row_i, :len(seq)] = 1
    return input_ids.to(device, non_blocking=True), attn_mask.to(device, non_blocking=True)


def _train_loop(
    model,
    tok,
    items,
    mode,
    epochs,
    batch_size,
    lr,
    weight_decay,
    warmup_ratio,
    grad_clip,
    loss_weights,
    seed,
    use_perm_consistency=False,
    perm_lambda=1.0,
    max_length=1024,
):
    import torch
    import torch.nn.functional as F

    _set_all_seeds(seed)
    device = "cuda"
    model.to(device)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    no_decay = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight")
    pg = [
        {"params": [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)], "weight_decay": weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(pg, lr=lr)
    steps_per_epoch = math.ceil(len(items) / batch_size)
    total_steps = steps_per_epoch * epochs
    warmup_steps = max(1, int(round(total_steps * warmup_ratio)))

    def lr_lambda(step):
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return max(0.0, float(total_steps - step) / float(max(1, total_steps - warmup_steps)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    wg, ws = float(loss_weights[0]), float(loss_weights[1])
    wsum = max(wg + ws, 1e-6)
    torch.cuda.reset_peak_memory_stats()
    t0 = time.monotonic()
    history = []
    global_step = 0
    total_perm_pairs = 0

    for ep in range(epochs):
        model.train()
        rng = random.Random(seed + ep * 1009)
        batches = _make_length_batches(items, batch_size, rng)
        ep_loss = 0.0
        ep_perm_mse = 0.0
        ep_perm_pairs = 0
        ep_g_ok = ep_s_ok = ep_n = 0

        for b_idxs in batches:
            b_items = [items[i] for i in b_idxs]
            input_ids, attn_mask = _pad_batch([it["ids"] for it in b_items], pad_id, device)
            g_tgt = torch.tensor([it["gain"] for it in b_items], dtype=torch.float32, device=device)
            s_tgt = torch.tensor([it["suff"] for it in b_items], dtype=torch.float32, device=device)

            perm_pos = []
            perm_id_lists = []
            if mode == "dual" and use_perm_consistency:
                perm_rng = random.Random(seed * 31 + ep * 10007 + global_step)
                for row_i, it in enumerate(b_items):
                    if len(it["pref"]) >= 2:
                        p_perm = permute_prefix_indices(it["pref"], perm_rng)
                        p_text = format_selected(it["record"]["docs"], p_perm)
                        p_ids, _ = pack_input(
                            it["record"]["q"], p_text, it["record"]["docs"][it["cand"]], tok, max_length
                        )
                        perm_pos.append(row_i)
                        perm_id_lists.append(p_ids)

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f"Non-finite logits at ep={ep} step={global_step}")
                l_gain = F.binary_cross_entropy_with_logits(logits[:, 0].float(), g_tgt)
                if mode == "dual":
                    # Equal per-example weight (1/B): blend orig & perm only on permutable rows (fixes M3).
                    l_suff_per = F.binary_cross_entropy_with_logits(logits[:, 1].float(), s_tgt, reduction="none")
                    if perm_pos:
                        p_ids_t, p_mask_t = _pad_batch(perm_id_lists, pad_id, device)
                        p_logits = model(input_ids=p_ids_t, attention_mask=p_mask_t).logits
                        if not torch.isfinite(p_logits).all():
                            raise FloatingPointError(f"Non-finite perm logits at ep={ep} step={global_step}")
                        idx_t = torch.tensor(perm_pos, dtype=torch.long, device=device)
                        l_suff_perm_per = F.binary_cross_entropy_with_logits(
                            p_logits[:, 1].float(), s_tgt[idx_t], reduction="none"
                        )
                        blended = l_suff_per.clone()
                        blended[idx_t] = 0.5 * (l_suff_per[idx_t] + l_suff_perm_per)
                        l_suff = blended.mean()
                        p_orig = logits[idx_t, 1].float().sigmoid()
                        p_perm = p_logits[:, 1].float().sigmoid()
                        l_cons = F.mse_loss(p_orig, p_perm)
                        loss = (wg * l_gain + ws * l_suff) / wsum + float(perm_lambda) * l_cons
                        ep_perm_mse += float(l_cons.item()) * len(perm_pos)
                        ep_perm_pairs += len(perm_pos)
                        total_perm_pairs += len(perm_pos)
                    else:
                        loss = (wg * l_gain + ws * l_suff_per.mean()) / wsum
                else:
                    loss = l_gain

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            sched.step()
            global_step += 1

            bs = len(b_items)
            ep_loss += float(loss.item()) * bs
            ep_n += bs
            with torch.no_grad():
                ep_g_ok += int(((logits[:, 0].float().sigmoid() >= 0.5).float() == g_tgt).sum().item())
                if mode == "dual":
                    ep_s_ok += int(((logits[:, 1].float().sigmoid() >= 0.5).float() == s_tgt).sum().item())

        row = {
            "epoch": ep + 1,
            "loss": ep_loss / max(1, ep_n),
            "gain_acc": ep_g_ok / max(1, ep_n),
            "suff_acc": ep_s_ok / max(1, ep_n) if mode == "dual" else None,
            "perm_mse": ep_perm_mse / max(1, ep_perm_pairs) if (mode == "dual" and use_perm_consistency) else None,
            "perm_pairs_epoch": int(ep_perm_pairs) if (mode == "dual" and use_perm_consistency) else 0,
            "lr_end": float(sched.get_last_lr()[0]),
        }
        history.append(row)
        print(f"  ep {ep+1}/{epochs}: loss={row['loss']:.4f} g_acc={row['gain_acc']:.4f} s_acc={row['suff_acc']} perm_mse={row['perm_mse']}", flush=True)

    return {
        "history": history,
        "total_steps": global_step,
        "total_perm_pairs": int(total_perm_pairs),
        "train_seconds": time.monotonic() - t0,
        "peak_allocated_bytes": int(torch.cuda.max_memory_allocated()),
    }


def cmd_prepare(cfg, out, cfg_path=None):
    data_cfg = cfg["data"]
    sp = cfg["splits"]
    sdir = out / "splits"
    sdir.mkdir(parents=True, exist_ok=True)

    checks = [
        ("hotpot_train", "hotpot_train_sha256"),
        ("hotpot_val", "hotpot_val_sha256"),
        ("musique_train", "musique_train_sha256"),
        ("musique_dev", "musique_dev_sha256"),
        ("twowiki_dev", "twowiki_dev_sha256"),
    ]
    verified = {}
    for k, hk in checks:
        p = Path(data_cfg[k])
        got = _sha256_file(p)
        if got != data_cfg[hk]:
            raise ValueError(f"SHA mismatch for {k}: {got} != {data_cfg[hk]}")
        verified[k] = got
        print(f"SHA OK: {k} ({got[:12]}...)", flush=True)

    # Pre-flight check 2nd reader availability before burning GPU hours (M7).
    r2_cands = _resolve_reader2_candidates(cfg["models"])
    if r2_cands:
        p0, n0, fb0 = r2_cands[0]
        print(f"READER2 OK: {n0} at {p0} (fallback={fb0}, total_valid={len(r2_cands)})", flush=True)
    else:
        print(
            f"READER2 WARNING: missing valid weights at {cfg['models']['reader2_local_path']}. "
            f"Download hint: modelscope download --model {cfg['models']['reader2']} "
            f"--local_dir {cfg['models']['reader2_local_path']}",
            flush=True,
        )

    pm = json.loads(Path(data_cfg["pilot_manifest"]).read_text(encoding="utf-8"))
    pilot_ids = {str(x) for x in pm["train_ids"] + pm["holdout_ids"]}
    pilot_qs = set()
    import pyarrow.parquet as pq
    for b in pq.ParquetFile(data_cfg["hotpot_train"]).iter_batches(batch_size=1024):
        for r in b.to_pylist():
            if str(r["id"]) in pilot_ids:
                pilot_qs.add(norm(r["question"]))

    seen_train_dev = set(pilot_qs)
    seed = sp["seed"]

    train_hp = sample_stratified(Path(data_cfg["hotpot_train"]), sp["train_hotpot"], seen_train_dev, pilot_ids, seed=seed, strata_key="kind", answerable=True)
    dev_hp = sample_stratified(Path(data_cfg["hotpot_train"]), sp["dev_hotpot"], seen_train_dev, pilot_ids, seed=seed + 1, strata_key="kind", answerable=True)
    train_mq = sample_stratified(Path(data_cfg["musique_train"]), sp["train_musique"], seen_train_dev, pilot_ids, seed=seed + 2, strata_key="hops", min_per_stratum={4: sp["min_musique_4hop_train"]}, answerable=True)
    dev_mq = sample_stratified(Path(data_cfg["musique_train"]), sp["dev_musique"], seen_train_dev, pilot_ids, seed=seed + 3, strata_key="hops", min_per_stratum={4: sp["min_musique_4hop_dev"]}, answerable=True)

    seen_eval = set(seen_train_dev)
    eval_hp = sample_stratified(Path(data_cfg["hotpot_val"]), sp["eval_hotpot"], seen_eval, pilot_ids, seed=seed + 10, strata_key="kind", answerable=True)
    eval_mq_ans = sample_stratified(Path(data_cfg["musique_dev"]), sp["eval_musique_ans"], seen_eval, pilot_ids, seed=seed + 11, strata_key="hops", min_per_stratum={4: sp["min_musique_4hop_eval"]}, answerable=True)

    ans_ids_set = {r["id"] for r in eval_mq_ans}
    unans_paired, seen_unans = [], set()
    for row in rows(Path(data_cfg["musique_dev"]), answerable=False):
        r = parse(row, allow_unanswerable=True)
        if r is None:
            continue
        nq = norm(r["q"])
        if nq in seen_train_dev or nq in seen_unans:
            continue
        seen_unans.add(nq)
        if r["id"] in ans_ids_set:
            unans_paired.append(r)
    rng_u = random.Random(seed + 12)
    rng_u.shuffle(unans_paired)
    if len(unans_paired) < sp["eval_musique_unans"]:
        raise AssertionError(
            f"Insufficient paired unanswerable MuSiQue items: need {sp['eval_musique_unans']}, got {len(unans_paired)}"
        )
    eval_mq_unans = unans_paired[:sp["eval_musique_unans"]]

    eval_two = sample_stratified(Path(data_cfg["twowiki_dev"]), sp["eval_twowiki"], seen_eval, pilot_ids, seed=seed + 13, strata_key="kind", answerable=True)

    prior_ids = set(pilot_ids)
    for lst in (train_hp, dev_hp, train_mq, dev_mq, eval_hp, eval_mq_ans, eval_mq_unans, eval_two):
        prior_ids.update(str(r["id"]) for r in lst)
    eval_two_confirm = sample_stratified(
        Path(data_cfg["twowiki_dev"]),
        sp["eval_twowiki_confirm"],
        seen_eval,
        prior_ids,
        seed=sp["confirm_seed"],
        strata_key="hops",
        min_per_stratum={4: sp["min_twowiki_4hop_confirm"]},
        answerable=True,
    )
    confirm_4hop = sum(1 for r in eval_two_confirm if r["hops"] == 4)
    if confirm_4hop < sp["min_twowiki_4hop_confirm"]:
        raise AssertionError(
            f"eval_twowiki_confirm 4-hop count below target: {confirm_4hop} < {sp['min_twowiki_4hop_confirm']}"
        )

    splits_map = {
        "train_hotpot": train_hp,
        "train_musique": train_mq,
        "dev_hotpot": dev_hp,
        "dev_musique": dev_mq,
        "eval_hotpot": eval_hp,
        "eval_musique_ans": eval_mq_ans,
        "eval_musique_unans": eval_mq_unans,
        "eval_twowiki": eval_two,
        "eval_twowiki_confirm": eval_two_confirm,
    }
    disjoint_names = [k for k in splits_map if k != "eval_musique_unans"]
    q_sets = {"pilot": pilot_qs, **{k: {norm(r["q"]) for r in splits_map[k]} for k in disjoint_names}}
    id_sets = {"pilot": pilot_ids, **{k: {str(r["id"]) for r in splits_map[k]} for k in disjoint_names}}
    all_names = list(q_sets.keys())
    for i in range(len(all_names)):
        for j in range(i + 1, len(all_names)):
            ni, nj = all_names[i], all_names[j]
            if q_sets[ni] & q_sets[nj]:
                raise AssertionError(f"Question overlap between {ni} and {nj}")
            if id_sets[ni] & id_sets[nj]:
                raise AssertionError(f"ID overlap between {ni} and {nj}")
    unans_qs = {norm(r["q"]) for r in eval_mq_unans}
    for k in ("pilot", "train_hotpot", "dev_hotpot", "train_musique", "dev_musique", "eval_twowiki", "eval_twowiki_confirm"):
        if unans_qs & q_sets[k]:
            raise AssertionError(f"Unans overlap with {k}")

    summary = {
        "verified_sha256": verified,
        "pilot_excluded_ids": len(pilot_ids),
        "pilot_excluded_questions": len(pilot_qs),
        "musique_unans_paired_count": len(eval_mq_unans),
        "twowiki_confirm_4hop_count": int(confirm_4hop),
        "source_sha256": _source_digests(cfg_path),
        "splits": {},
    }
    for name, lst in splits_map.items():
        _write_jsonl(sdir / f"{name}.jsonl", lst)
        summary["splits"][name] = split_summary(lst)
        print(f"  {name}: {len(lst)} records, hops={summary['splits'][name]['hops']}", flush=True)
    _write_json(sdir / "summary.json", summary)
    print("PREPARE OK (9 splits + pilot verified, 100% paired unans, confirm 4-hop >= target)", flush=True)


def cmd_overfit(cfg, out, cfg_path=None):
    """Overfit sanity check WITH perm consistency + max-length peak-VRAM probe (M5)."""
    import torch

    tr = cfg["training"]
    mcfg = cfg["models"]
    hp = _read_jsonl(out / "splits/train_hotpot.jsonl")[:tr["overfit_questions"] // 2]
    mq = _read_jsonl(out / "splits/train_musique.jsonl")[:tr["overfit_questions"] - tr["overfit_questions"] // 2]
    mini = hp + mq

    _set_all_seeds(42)
    model, tok = load_selector(mcfg["primary"], mcfg["primary_revision"], mode="dual", local_only=True)
    items, tp_c, tc_c = _prepare_training_items(mini, tok, "cond_dual", seed=42, max_length=tr["max_length"], max_passages=tr["max_passages"])
    res = _train_loop(
        model, tok, items, mode="dual",
        epochs=tr["overfit_epochs"], batch_size=tr["batch_size"],
        lr=tr["overfit_lr"], weight_decay=0.0, warmup_ratio=0.05,
        grad_clip=tr["grad_clip"], loss_weights=tr["loss_weights"], seed=42,
        use_perm_consistency=True, perm_lambda=tr["perm_consistency_lambda"],
        max_length=tr["max_length"],
    )
    last = res["history"][-1]

    # 2-step synthetic max-length dual-forward peak-VRAM probe so AdamW m/v states are resident (#13).
    torch.cuda.reset_peak_memory_stats()
    bs, seq_l = int(tr["batch_size"]), int(tr["max_length"])
    syn_ids = torch.randint(10, 1000, (bs, seq_l), dtype=torch.long, device="cuda")
    syn_mask = torch.ones((bs, seq_l), dtype=torch.long, device="cuda")
    syn_tgt = torch.zeros((bs,), dtype=torch.float32, device="cuda")
    opt_p = torch.optim.AdamW(model.parameters(), lr=1e-5)
    for _ in range(2):
        opt_p.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lo1 = model(input_ids=syn_ids, attention_mask=syn_mask).logits
            lo2 = model(input_ids=syn_ids, attention_mask=syn_mask).logits
            loss_p = (
                torch.nn.functional.binary_cross_entropy_with_logits(lo1[:, 0].float(), syn_tgt)
                + torch.nn.functional.binary_cross_entropy_with_logits(lo1[:, 1].float(), syn_tgt)
                + torch.nn.functional.mse_loss(lo1[:, 1].float().sigmoid(), lo2[:, 1].float().sigmoid())
            )
        loss_p.backward()
        opt_p.step()
    torch.cuda.synchronize()
    max_len_probe_bytes = int(torch.cuda.max_memory_allocated())
    del opt_p, syn_ids, syn_mask, syn_tgt, lo1, lo2, loss_p

    passed = last["loss"] < 0.05 and last["gain_acc"] >= 0.99 and last["suff_acc"] >= 0.99
    _write_json(out / "overfit.json", {
        "passed": passed, "n_questions": len(mini), "n_examples": len(items),
        "trunc_prefix": tp_c, "trunc_cand": tc_c,
        "max_len_perm_probe_peak_bytes": max_len_probe_bytes,
        "source_sha256": _source_digests(cfg_path),
        "splits_summary_sha256": _splits_sha(out),
        **res,
    })
    del model
    torch.cuda.empty_cache()
    if not passed:
        raise RuntimeError(f"Overfit check FAILED: {last}")
    print(f"OVERFIT PASSED: loss={last['loss']:.4f} g={last['gain_acc']:.4f} s={last['suff_acc']:.4f} probe_peak={max_len_probe_bytes/1e9:.2f}GB", flush=True)


def cmd_oof_prefixes(cfg, out, seed, force=False, cfg_path=None):
    """2-fold out-of-fold trajectory generation on train_hotpot + train_musique (leak-free)."""
    import torch

    tr = cfg["training"]
    mcfg = cfg["models"]
    oof_dir = out / "oof"
    oof_dir.mkdir(parents=True, exist_ok=True)
    oof_path = oof_dir / f"s{seed}.json"
    meta_path = oof_dir / f"s{seed}.meta.json"
    cur_src = _source_digests(cfg_path)
    sp_sha = _splits_sha(out)
    if oof_path.exists() and not force:
        _verify_cache_meta(meta_path, {"source_sha256": cur_src, "splits_summary_sha256": sp_sha, "seed": seed}, f"oof_s{seed}")
        print(f"SKIP oof_prefixes s{seed} (cache verified)", flush=True)
        return

    train_recs = _read_jsonl(out / "splits/train_hotpot.jsonl") + _read_jsonl(out / "splits/train_musique.jsonl")
    idxs = list(range(len(train_recs)))
    random.Random(seed + 777).shuffle(idxs)
    n_folds = int(tr["oof_folds"])
    oof_map = {}
    fold_map = {}

    for fold in range(n_folds):
        val_set = set(idxs[fold::n_folds])
        tr_recs = [train_recs[i] for i in range(len(train_recs)) if i not in val_set]
        va_recs = [train_recs[i] for i in range(len(train_recs)) if i in val_set]
        assert not ({r["id"] for r in tr_recs} & {r["id"] for r in va_recs}), "OOF fold overlap!"
        print(f"=== OOF s{seed} fold {fold+1}/{n_folds}: train={len(tr_recs)}, val={len(va_recs)} ===", flush=True)
        _set_all_seeds(seed + fold * 13)
        model, tok = load_selector(mcfg["primary"], mcfg["primary_revision"], mode="dual", local_only=True)
        items, _, _ = _prepare_training_items(tr_recs, tok, "cond_dual", seed=seed + fold * 13, max_length=tr["max_length"], max_passages=tr["max_passages"])
        _train_loop(
            model, tok, items, mode="dual",
            epochs=int(tr["oof_epochs"]), batch_size=tr["batch_size"],
            lr=tr["lr"], weight_decay=tr["weight_decay"], warmup_ratio=tr["warmup_ratio"],
            grad_clip=tr["grad_clip"], loss_weights=tr["loss_weights"], seed=seed + fold * 13,
            max_length=tr["max_length"],
        )
        model.eval()
        trajs = run_closed_pool_batch(
            va_recs, model, tok, mode="cond_dual",
            max_passages=tr["max_passages"], max_length=tr["max_length"],
            batch_size=int(cfg["eval"]["inference_batch_size"]),
        )
        for r_v, tr_i in zip(va_recs, trajs):
            assert str(r_v["id"]) == str(tr_i["id"]), "OOF trajectory ID misalignment!"
            oof_map[str(tr_i["id"])] = tr_i
            fold_map[str(tr_i["id"])] = int(fold)
        del model
        torch.cuda.empty_cache()

    expected_ids = {str(r["id"]) for r in train_recs}
    if set(oof_map.keys()) != expected_ids:
        raise AssertionError(f"OOF ID set mismatch: got {len(oof_map)}, expected {len(expected_ids)}")
    _write_json(oof_path, oof_map)
    _write_json(meta_path, {
        "source_sha256": cur_src,
        "splits_summary_sha256": sp_sha,
        "seed": seed,
        "n_records": len(oof_map),
        "record_ids_sha256": _sha256_bytes("\n".join(sorted(expected_ids)).encode("utf-8")),
        "fold_map": fold_map,
    })
    print(f"Saved OOF trajectories for seed {seed}: {len(oof_map)} records", flush=True)


def cmd_train(cfg, out, family, seed, force=False, cfg_path=None):
    import torch

    tr = cfg["training"]
    mcfg = cfg["models"]
    tag = f"{family}_s{seed}"
    mdir = out / "models" / tag
    cur_src = _source_digests(cfg_path)
    sp_sha = _splits_sha(out)
    if (mdir / "train_manifest.json").exists() and not force:
        prev = json.loads((mdir / "train_manifest.json").read_text(encoding="utf-8"))
        if prev.get("source_sha256") != cur_src or prev.get("splits_summary_sha256") != sp_sha:
            raise RuntimeError(f"Stale checkpoint {tag}: digest mismatch. Use --force-retrain or fresh --run-dir.")
        print(f"SKIP {tag} (digests verified)", flush=True)
        return

    mdir.mkdir(parents=True, exist_ok=True)
    train_recs = _read_jsonl(out / "splits/train_hotpot.jsonl") + _read_jsonl(out / "splits/train_musique.jsonl")
    mode = FAMILY_MODE_LOAD[family]
    is_raw = family == "modernbert_dual"
    src_path = mcfg["control_local_path"] if is_raw else mcfg["primary"]
    rev = mcfg["control_revision"] if is_raw else mcfg["primary_revision"]
    use_perm = family in ("cond_dual_perm", "cond_dual_errpref_perm")
    use_errpref = family in ("cond_dual_errpref", "cond_dual_errpref_perm")

    oof_map = None
    if use_errpref:
        oof_path = out / "oof" / f"s{seed}.json"
        oof_meta_path = out / "oof" / f"s{seed}.meta.json"
        if not oof_path.is_file():
            raise RuntimeError(f"Missing OOF trajectories {oof_path}; run oof_prefixes first.")
        exp_ids = sorted(str(r["id"]) for r in train_recs)
        exp_ids_sha = _sha256_bytes("\n".join(exp_ids).encode("utf-8"))
        _verify_cache_meta(
            oof_meta_path,
            {"source_sha256": cur_src, "splits_summary_sha256": sp_sha, "seed": seed, "record_ids_sha256": exp_ids_sha},
            f"oof_s{seed}",
        )
        oof_meta = json.loads(oof_meta_path.read_text(encoding="utf-8"))
        fold_map = oof_meta.get("fold_map") or {}
        oof_map = json.loads(oof_path.read_text(encoding="utf-8"))
        # Strict per-record ID, deterministic fold assignment, and unique non-empty steps validation (#8, #3).
        idxs_exp = list(range(len(train_recs)))
        random.Random(seed + 777).shuffle(idxs_exp)
        n_folds = int(tr["oof_folds"])
        expected_fold = {}
        for f_idx in range(n_folds):
            for rec_pos in idxs_exp[f_idx::n_folds]:
                expected_fold[str(train_recs[rec_pos]["id"])] = int(f_idx)
        for rid in exp_ids:
            if rid not in oof_map or rid not in fold_map:
                raise RuntimeError(f"OOF cache missing record/fold for {rid}")
            if int(fold_map[rid]) != expected_fold[rid]:
                raise RuntimeError(f"OOF fold mismatch for {rid}: got {fold_map[rid]}, expected {expected_fold[rid]}")
            tr_o = oof_map[rid]
            steps_o = tr_o.get("steps") or []
            if str(tr_o.get("id")) != rid or not steps_o:
                raise RuntimeError(f"Invalid OOF trajectory content for {rid}")
            chosen_o = [int(st["chosen"]) for st in steps_o]
            if len(chosen_o) != len(set(chosen_o)):
                raise RuntimeError(f"Duplicate chosen index inside OOF trajectory for {rid}")

    print(f"=== TRAIN {tag} (mode={mode}, raw={is_raw}, errpref={use_errpref}, perm={use_perm}) ===", flush=True)
    _set_all_seeds(seed)
    model, tok = load_selector(src_path, rev, mode=mode, is_raw_modernbert=is_raw, local_only=True)
    pooling = getattr(model.config, "classifier_pooling", None)
    items, tp_c, tc_c = _prepare_training_items(train_recs, tok, family, seed=seed, max_length=tr["max_length"], oof_map=oof_map, max_passages=tr["max_passages"])
    g_pos = sum(1 for it in items if it["gain"] == 1.0)
    s_pos = sum(1 for it in items if it["suff"] == 1.0) if mode == "dual" else 0
    by_len = Counter((len(it["pref"]) + 1, int(it["gain"]), int(it["suff"])) for it in items)
    by_len_str = {f"len{k[0]}_g{k[1]}_s{k[2]}": int(v) for k, v in sorted(by_len.items())}

    mb_weights_sha = None
    if is_raw:
        wpath = Path(src_path) / "model.safetensors"
        mb_weights_sha = _sha256_file(wpath)
        exp_sha = mcfg.get("control_weights_sha256")
        if exp_sha and mb_weights_sha != exp_sha:
            raise RuntimeError(f"Raw ModernBERT SHA mismatch: {mb_weights_sha} != {exp_sha}")

    res = _train_loop(
        model, tok, items, mode=mode,
        epochs=tr["epochs"], batch_size=tr["batch_size"],
        lr=tr["lr"], weight_decay=tr["weight_decay"], warmup_ratio=tr["warmup_ratio"],
        grad_clip=tr["grad_clip"], loss_weights=tr["loss_weights"], seed=seed,
        use_perm_consistency=use_perm, perm_lambda=tr["perm_consistency_lambda"],
        max_length=tr["max_length"],
    )
    model.save_pretrained(mdir, safe_serialization=True)
    tok.save_pretrained(mdir)
    _write_json(mdir / "train_manifest.json", {
        "tag": tag, "family": family, "mode": mode, "is_raw_modernbert": is_raw,
        "use_errpref": use_errpref, "use_perm_consistency": use_perm,
        "seed": seed, "base_model": src_path,
        "base_revision": rev if not is_raw else None,
        "base_weights_sha256": mb_weights_sha,
        "classifier_pooling": pooling,
        "seeded_before_model_load": True,
        "source_sha256": cur_src,
        "splits_summary_sha256": sp_sha,
        "n_questions": len(train_recs), "n_examples": len(items),
        "trunc_prefix": tp_c, "trunc_cand": tc_c,
        "label_balance": {"gain_pos": g_pos, "suff_pos": s_pos, "total": len(items)},
        "label_balance_by_len": by_len_str,
        **res,
    })
    del model
    torch.cuda.empty_cache()
    print(f"Saved {tag} in {res['train_seconds']:.1f}s (peak {res['peak_allocated_bytes']/1e9:.2f}GB)", flush=True)


def _eval_paired_sufficiency(records, model, tok, max_length, batch_size):
    triples = []
    for r in records:
        (pp, pc), (np_, nc), (rp, rc) = pairs(r)
        triples.append((r["q"], format_selected(r["docs"], pp), r["docs"][pc]))
        triples.append((r["q"], format_selected(r["docs"], np_), r["docs"][nc]))
        triples.append((r["q"], format_selected(r["docs"], rp), r["docs"][rc]))
    trunc_flags = []
    for q, s, d in triples:
        _, (dp, dc) = pack_input(q, s, d, tok, max_length)
        trunc_flags.append((dp > 0) or (dc > 0))
    probs, tp_c, tc_c, _, _ = score_pairs(model, tok, triples, max_length, batch_size)
    pos_p, neg_p, rev_p = probs[0::3, 1], probs[1::3, 1], probs[2::3, 1]
    pos_tr = np.array(trunc_flags[0::3], dtype=bool)
    rev_tr = np.array(trunc_flags[2::3], dtype=bool)
    y_true = np.concatenate([np.ones(len(records), dtype=int), np.zeros(len(records), dtype=int)])
    y_score = np.concatenate([pos_p, neg_p])
    hops_arr = np.array([r["hops"] for r in records])
    mask_3p = hops_arr >= 3
    mask_3p_untr = mask_3p & (~pos_tr) & (~rev_tr)

    per_item = [
        {
            "id": str(r["id"]), "hops": int(r["hops"]),
            "pos_suff": float(pos_p[i]), "neg_suff": float(neg_p[i]), "rev_suff": float(rev_p[i]),
            "pos_trunc": bool(pos_tr[i]), "rev_trunc": bool(rev_tr[i]),
        }
        for i, r in enumerate(records)
    ]
    return {
        "n_pairs": len(records),
        "auroc": float(compute_auroc(y_true, y_score)),
        "pair_rank_acc": float(np.mean(pos_p > neg_p)),
        "n_ge3hop": int(np.sum(mask_3p)),
        "n_ge3hop_untrunc": int(np.sum(mask_3p_untr)),
        "order_perm_abs_diff": float(np.mean(np.abs(pos_p[mask_3p] - rev_p[mask_3p]))) if np.any(mask_3p) else 0.0,
        "order_perm_flip_rate_at_05": float(np.mean((pos_p[mask_3p] >= 0.5) != (rev_p[mask_3p] >= 0.5))) if np.any(mask_3p) else 0.0,
        "order_perm_flip_rate_at_05_untrunc": float(np.mean((pos_p[mask_3p_untr] >= 0.5) != (rev_p[mask_3p_untr] >= 0.5))) if np.any(mask_3p_untr) else 0.0,
        "trunc_prefix": int(tp_c), "trunc_cand": int(tc_c),
        "per_item": per_item,
    }


def _eval_real_prefix_flips(records, trajs, model, tok, tau, max_length, batch_size):
    triples, meta = [], []
    for r, tr in zip(records, trajs):
        rep = replay_trajectory(tr, "suff_stop", threshold=tau, max_passages=len(tr["steps"]))
        sel = rep["selected"]
        if len(sel) < 3:
            continue
        pref, cand = sel[:-1], sel[-1]
        rev = list(reversed(pref))
        _, (dp1, dc1) = pack_input(r["q"], format_selected(r["docs"], pref), r["docs"][cand], tok, max_length)
        _, (dp2, dc2) = pack_input(r["q"], format_selected(r["docs"], rev), r["docs"][cand], tok, max_length)
        triples.append((r["q"], format_selected(r["docs"], pref), r["docs"][cand]))
        triples.append((r["q"], format_selected(r["docs"], rev), r["docs"][cand]))
        meta.append((dp1 > 0 or dc1 > 0) or (dp2 > 0 or dc2 > 0))
    if not meta:
        return {"n": 0, "n_untrunc": 0, "abs_diff": 0.0, "flip_at_05": 0.0, "flip_at_tau": 0.0, "flip_at_tau_untrunc": 0.0}
    probs, *_ = score_pairs(model, tok, triples, max_length, batch_size)
    p_orig, p_rev = probs[0::2, 1], probs[1::2, 1]
    untr = ~np.array(meta, dtype=bool)
    return {
        "n": int(len(meta)), "n_untrunc": int(np.sum(untr)),
        "abs_diff": float(np.mean(np.abs(p_orig - p_rev))),
        "flip_at_05": float(np.mean((p_orig >= 0.5) != (p_rev >= 0.5))),
        "flip_at_tau": float(np.mean((p_orig >= tau) != (p_rev >= tau))),
        "flip_at_tau_untrunc": float(np.mean((p_orig[untr] >= tau) != (p_rev[untr] >= tau))) if np.any(untr) else 0.0,
    }


def _metrics_from_trajs(records, trajs, policy, threshold=0.5, fixed_k=2, max_passages=5, gain_threshold=None, meta_model=None):
    f1s, fcrs, depths, calls_l, prems, affs, exhs, fs_l, rej_l = [], [], [], [], [], [], [], [], []
    by_hop = defaultdict(lambda: {"f1": [], "fcr": [], "depth": [], "prem": []})
    for r, tr in zip(records, trajs):
        rep = replay_trajectory(tr, policy, threshold=threshold, fixed_k=fixed_k, max_passages=max_passages, gain_threshold=gain_threshold, meta_model=meta_model)
        calls_l.append(rep["calls"])
        depths.append(len(rep["selected"]))
        affs.append(float(rep["stopped_affirmatively"]))
        exhs.append(float(rep["budget_exhausted"]))
        if r.get("is_answerable", True):
            f1 = paragraph_set_f1(rep["selected"], r["gold"])
            fcr = full_chain_recall(rep["selected"], r["gold"])
            prem = float(rep["stopped_affirmatively"] and fcr < 1.0)
            f1s.append(f1)
            fcrs.append(fcr)
            prems.append(prem)
            h = str(r["hops"])
            by_hop[h]["f1"].append(f1)
            by_hop[h]["fcr"].append(fcr)
            by_hop[h]["depth"].append(len(rep["selected"]))
            by_hop[h]["prem"].append(prem)
        else:
            fs = float(rep["stopped_affirmatively"])
            fs_l.append(fs)
            rej_l.append(1.0 - fs)
    return {
        "n": len(records),
        "para_f1": float(np.mean(f1s)) if f1s else None,
        "full_chain_recall": float(np.mean(fcrs)) if fcrs else None,
        "avg_passages": float(np.mean(depths)) if depths else 0.0,
        "avg_calls": float(np.mean(calls_l)) if calls_l else 0.0,
        "affirmative_stop_rate": float(np.mean(affs)) if affs else 0.0,
        "budget_exhausted_rate": float(np.mean(exhs)) if exhs else 0.0,
        "premature_stop_rate": float(np.mean(prems)) if prems else None,
        "false_sufficient_rate": float(np.mean(fs_l)) if fs_l else None,
        "rejection_rate": float(np.mean(rej_l)) if rej_l else None,
        "by_hop": {h: {"para_f1": float(np.mean(d["f1"])), "full_chain_recall": float(np.mean(d["fcr"])), "avg_passages": float(np.mean(d["depth"])), "premature_stop_rate": float(np.mean(d["prem"]))} for h, d in sorted(by_hop.items())},
    }


def _calibrate_1d(dev_records, dev_trajs, policy, thresholds, max_premature, max_passages):
    grid = []
    for th in thresholds:
        m = _metrics_from_trajs(dev_records, dev_trajs, policy, threshold=th, max_passages=max_passages)
        grid.append({"threshold": float(th), "dev_f1": m["para_f1"], "dev_premature": m["premature_stop_rate"], "dev_avg_passages": m["avg_passages"], "dev_avg_calls": m["avg_calls"]})
    feasible = [g for g in grid if g["dev_premature"] <= max_premature + 1e-9]
    if feasible:
        best = max(feasible, key=lambda g: (g["dev_f1"], -g["dev_avg_calls"], -g["threshold"]))
        rule = f"max para_f1 subject to premature_stop_rate <= {max_premature:.2f}"
    else:
        best = min(grid, key=lambda g: (g["dev_premature"], -g["dev_f1"], g["dev_avg_calls"]))
        rule = f"min premature_stop_rate (none met <= {max_premature:.2f})"
    return float(best["threshold"]), rule, grid


def cmd_eval_closed(cfg, out, force=False, cfg_path=None):
    import torch

    tr, ev, mcfg = cfg["training"], cfg["eval"], cfg["models"]
    all_thresholds = sorted(set(ev["thresholds"] + ev["fine_thresholds"]))
    inf_bs = int(ev["inference_batch_size"])
    splits = {s: _read_jsonl(out / f"splits/{s}.jsonl") for s in ALL_SPLIT_NAMES}
    dev_combined = splits["dev_hotpot"] + splits["dev_musique"]

    specs = [("frozen_gte", "indep", mcfg["primary"], mcfg["primary_revision"], False)]
    for fam, mode, is_raw in ALL_FAMILIES:
        for seed in tr["seeds"]:
            tag = f"{fam}_s{seed}"
            mdir = out / "models" / tag
            if (mdir / "train_manifest.json").exists():
                specs.append((tag, mode, str(mdir), None, is_raw))

    tdir = out / "trajs"
    tdir.mkdir(parents=True, exist_ok=True)
    cur_src = _source_digests(cfg_path)
    sp_sha = _splits_sha(out)
    eval_summary = {}

    for tag, mode, path_or_id, rev, is_raw in specs:
        print(f"=== EVAL CLOSED: {tag} (mode={mode}) ===", flush=True)
        model_tdir = tdir / tag
        model_tdir.mkdir(parents=True, exist_ok=True)
        tm_path = Path(path_or_id) / "train_manifest.json"
        tm_sha = _sha256_file(tm_path) if tag != "frozen_gte" and tm_path.is_file() else None
        if tag != "frozen_gte" and tm_path.is_file():
            tm_obj = json.loads(tm_path.read_text(encoding="utf-8"))
            if tm_obj.get("source_sha256") != cur_src or tm_obj.get("splits_summary_sha256") != sp_sha:
                raise RuntimeError(f"Stale model manifest for {tag}: source/splits digest mismatch.")
        meta_path = model_tdir / "cache_meta.json"

        # Atomic per-split resume metadata (fixes H4).
        if force or not meta_path.is_file():
            meta = {"source_sha256": cur_src, "splits_summary_sha256": sp_sha, "train_manifest_sha256": tm_sha, "completed_splits": [], "completed_pairs": [], "completed_abls": []}
        else:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            if meta.get("source_sha256") != cur_src or meta.get("splits_summary_sha256") != sp_sha or meta.get("train_manifest_sha256") != tm_sha:
                raise RuntimeError(f"Stale trajectory cache for {tag}: digest mismatch. Use --force or fresh --run-dir.")

        pair_splits = ("dev_hotpot", "dev_musique", "eval_hotpot", "eval_musique_ans", "eval_twowiki", "eval_twowiki_confirm")
        need_splits = [s for s in ALL_SPLIT_NAMES if force or s not in meta["completed_splits"] or not (model_tdir / f"{s}.json").exists()]
        need_pairs = [s for s in pair_splits if force or s not in meta["completed_pairs"] or not (model_tdir / f"pairs_{s}.json").exists()] if mode == "cond_dual" else []
        abl_keys = [f"{s}_{a}" for s in ("eval_hotpot", "eval_musique_ans") for a in ("no_prefix", "rand_prefix")] if tag.startswith("cond_dual_s") else []
        need_abls = [k for k in abl_keys if force or k not in meta["completed_abls"] or not (model_tdir / f"{k}.json").exists()]

        model = tok = None
        if need_splits or need_pairs or need_abls:
            load_mode = {"indep": "indep", "cond_gain": "gain_only", "cond_dual": "dual"}[mode]
            if tag == "frozen_gte":
                load_mode = "frozen"
            model, tok = load_selector(path_or_id, rev, mode=load_mode, is_raw_modernbert=is_raw, local_only=True, is_trained_checkpoint=(tag != "frozen_gte"))
            model.cuda().eval()
            for s in need_splits:
                trajs = run_closed_pool_batch(splits[s], model, tok, mode=mode, max_passages=tr["max_passages"], max_length=tr["max_length"], batch_size=inf_bs)
                _write_json(model_tdir / f"{s}.json", trajs)
                if s not in meta["completed_splits"]:
                    meta["completed_splits"].append(s)
                _write_json(meta_path, meta)
            for k in need_abls:
                sp_k, abl_k = k.rsplit("_", 2)[0], "_".join(k.rsplit("_", 2)[1:])
                _write_json(model_tdir / f"{k}.json", run_closed_pool_batch(splits[sp_k], model, tok, mode=mode, max_passages=tr["max_passages"], max_length=tr["max_length"], batch_size=inf_bs, ablation=abl_k))
                if k not in meta["completed_abls"]:
                    meta["completed_abls"].append(k)
                _write_json(meta_path, meta)
            for s in need_pairs:
                _write_json(model_tdir / f"pairs_{s}.json", _eval_paired_sufficiency(splits[s], model, tok, tr["max_length"], inf_bs))
                if s not in meta["completed_pairs"]:
                    meta["completed_pairs"].append(s)
                _write_json(meta_path, meta)

        trajs_by_split = {s: json.loads((model_tdir / f"{s}.json").read_text(encoding="utf-8")) for s in ALL_SPLIT_NAMES}
        dev_trajs = trajs_by_split["dev_hotpot"] + trajs_by_split["dev_musique"]

        entry = {"tag": tag, "mode": mode, "fixed": {}, "adaptive": None, "same_traj_policies": {}, "stopping_attribution": {}, "paired_sufficiency": {}, "real_prefix_flips": {}, "calibration": {}, "cross_domain_cal": {}, "ablations": {}}

        if mode in ("cond_dual", "cond_gain"):
            pol = "suff_stop" if mode == "cond_dual" else "gain_stop"
            tau, rule, grid = _calibrate_1d(dev_combined, dev_trajs, pol, all_thresholds, ev["max_premature_stop_target"], tr["max_passages"])
            entry["adaptive"] = {"policy": pol, "threshold": tau, "selection_rule": rule, "dev_grid": grid, "splits": {}, "sweeps": {}}
            tau_hp, _, _ = _calibrate_1d(splits["dev_hotpot"], trajs_by_split["dev_hotpot"], pol, all_thresholds, ev["max_premature_stop_target"], tr["max_passages"])
            tau_mq, _, _ = _calibrate_1d(splits["dev_musique"], trajs_by_split["dev_musique"], pol, all_thresholds, ev["max_premature_stop_target"], tr["max_passages"])
            entry["cross_domain_cal"] = {
                "dev_hotpot_tau": tau_hp, "dev_musique_tau": tau_mq, "combined_tau": tau,
                "hp_tau_on_eval": {s: _metrics_from_trajs(splits[s], trajs_by_split[s], pol, threshold=tau_hp, max_passages=tr["max_passages"]) for s in EVAL_SPLITS},
                "mq_tau_on_eval": {s: _metrics_from_trajs(splits[s], trajs_by_split[s], pol, threshold=tau_mq, max_passages=tr["max_passages"]) for s in EVAL_SPLITS},
            }

        for s in ALL_SPLIT_NAMES:
            entry["fixed"][s] = {str(k): _metrics_from_trajs(splits[s], trajs_by_split[s], "fixed", fixed_k=k, max_passages=tr["max_passages"]) for k in ev["fixed_depths"]}
            if entry["adaptive"] is not None:
                pol, tau = entry["adaptive"]["policy"], entry["adaptive"]["threshold"]
                entry["adaptive"]["splits"][s] = _metrics_from_trajs(splits[s], trajs_by_split[s], pol, threshold=tau, max_passages=tr["max_passages"])
                if s not in ("dev_hotpot", "dev_musique"):
                    entry["adaptive"]["sweeps"][s] = [{"threshold": th, **_metrics_from_trajs(splits[s], trajs_by_split[s], pol, threshold=th, max_passages=tr["max_passages"])} for th in all_thresholds]

        if mode == "cond_dual":
            locked_tau = entry["adaptive"]["threshold"]
            tau_g, rule_g, _ = _calibrate_1d(dev_combined, dev_trajs, "gain_stop", all_thresholds, ev["max_premature_stop_target"], tr["max_passages"])
            jc_ts, jc_gg, jc_rule, _ = calibrate_joint_conflict(dev_combined, dev_trajs, all_thresholds, ev["joint_gain_thresholds"], ev["max_premature_stop_target"], tr["max_passages"])
            meta_model, _ = fit_meta_stopper(dev_combined, dev_trajs, all_thresholds, ev["max_premature_stop_target"], tr["max_passages"])
            entry["same_traj_policies"] = {
                "gain_stop": {"threshold": tau_g, "rule": rule_g, "splits": {s: _metrics_from_trajs(splits[s], trajs_by_split[s], "gain_stop", threshold=tau_g, max_passages=tr["max_passages"]) for s in ALL_SPLIT_NAMES}},
                "joint_conflict_stop": {"tau_suff": jc_ts, "gamma_gain": jc_gg, "rule": jc_rule, "splits": {s: _metrics_from_trajs(splits[s], trajs_by_split[s], "joint_conflict_stop", threshold=jc_ts, gain_threshold=jc_gg, max_passages=tr["max_passages"]) for s in ALL_SPLIT_NAMES}},
                "meta_stopper": {"model": meta_model, "splits": {s: _metrics_from_trajs(splits[s], trajs_by_split[s], "meta_stopper", max_passages=tr["max_passages"], meta_model=meta_model) for s in ALL_SPLIT_NAMES}},
            }
            for s in EVAL_SPLITS:
                entry["stopping_attribution"][s] = compute_stopping_attribution(
                    splits[s], trajs_by_split[s],
                    lambda t, _tau=locked_tau: replay_trajectory(t, "suff_stop", threshold=_tau, max_passages=tr["max_passages"]),
                    max_passages=tr["max_passages"],
                )
                yt, yp = [], []
                for r, tr_i in zip(splits[s], trajs_by_split[s]):
                    sel = []
                    for st in tr_i["steps"][:tr["max_passages"]]:
                        sel.append(st["chosen"])
                        if st["suff"] is not None:
                            yt.append(full_chain_recall(sel, r["gold"]))
                            yp.append(st["suff"])
                entry["calibration"][s] = compute_calibration_metrics(yt, yp, n_bins=10)

            for s in pair_splits:
                pres = json.loads((model_tdir / f"pairs_{s}.json").read_text(encoding="utf-8"))
                clean = _strip_per_item(pres)
                m_tau = _paired_suff_threshold_metrics(pres["per_item"], locked_tau)
                items_3p = [x for x in pres["per_item"] if x["hops"] >= 3]
                items_3p_u = [x for x in items_3p if not x["pos_trunc"] and not x["rev_trunc"]]
                clean.update({
                    "paired_both_correct_at_tau": m_tau["paired_both_correct"],
                    "suff_f1_at_tau": m_tau["suff_f1"],
                    "locked_tau": float(locked_tau),
                    "order_perm_flip_rate_at_tau": float(np.mean([(x["pos_suff"] >= locked_tau) != (x["rev_suff"] >= locked_tau) for x in items_3p])) if items_3p else 0.0,
                    "order_perm_flip_rate_at_tau_untrunc": float(np.mean([(x["pos_suff"] >= locked_tau) != (x["rev_suff"] >= locked_tau) for x in items_3p_u])) if items_3p_u else 0.0,
                })
                entry["paired_sufficiency"][s] = clean

            if model is None:
                model, tok = load_selector(path_or_id, rev, mode="dual", is_raw_modernbert=is_raw, local_only=True, is_trained_checkpoint=True)
                model.cuda().eval()
            for s in ("eval_musique_ans", "eval_twowiki", "eval_twowiki_confirm"):
                entry["real_prefix_flips"][s] = _eval_real_prefix_flips(splits[s], trajs_by_split[s], model, tok, locked_tau, tr["max_length"], inf_bs)

        if tag.startswith("cond_dual_s"):
            for k in abl_keys:
                sp_k = k.rsplit("_", 2)[0]
                at = json.loads((model_tdir / f"{k}.json").read_text(encoding="utf-8"))
                entry["ablations"][k] = {
                    "k2": _metrics_from_trajs(splits[sp_k], at, "fixed", fixed_k=2, max_passages=tr["max_passages"]),
                    "adaptive": _metrics_from_trajs(splits[sp_k], at, "suff_stop", threshold=entry["adaptive"]["threshold"], max_passages=tr["max_passages"]),
                }

        if model is not None:
            del model
            torch.cuda.empty_cache()
        eval_summary[tag] = entry
        _write_json(out / "eval_closed_summary.json", eval_summary)
    print(f"EVAL CLOSED COMPLETE ({len(eval_summary)} models)", flush=True)


def _run_recovery_for_config(
    records, corpus_bm25, model, tok, tau, jc_ts, jc_gg,
    gain_model, gain_tau, ev, tr,
    cached_init_trajs, cached_gain_trajs, cached_orc_trajs,
    gain_ext_cache, gain_ext_key,
    unrec_excl=None, question_only_bm25=False,
):
    max_p, max_l, bs, top_k = tr["max_passages"], tr["max_length"], int(ev["inference_batch_size"]), int(ev["recovery_top_k"])
    unrec_excl = unrec_excl or {}

    reps = [replay_trajectory(t, "suff_stop", threshold=tau, max_passages=max_p) for t in cached_init_trajs]
    jc_reps = [replay_trajectory(t, "joint_conflict_stop", threshold=jc_ts, gain_threshold=jc_gg, max_passages=max_p) for t in cached_init_trajs]
    gain_reps = [replay_trajectory(t, "gain_stop", threshold=gain_tau, max_passages=max_p) for t in cached_gain_trajs]

    def _query_for(r, sel_idxs, use_unsynced_bug=False):
        if question_only_bm25:
            return r["q"]
        titles = []
        for j in sel_idxs[:2]:
            if use_unsynced_bug and r.get("removed_gold_idx") == j and r.get("removed_gold_title"):
                titles.append(str(r["removed_gold_title"]))
            elif r.get("titles"):
                titles.append(str(r["titles"][j]))
            else:
                titles.append(extract_title(r["docs"][j]))
        return r["q"] + " " + " ".join(titles)

    ext_records, jc_ext_records, gain_ext_records = [], [], []
    sim_old_bug_hits = []
    replaced_in_top2 = 0
    unrec_leak_hits = 0
    title_leak_hits = 0
    state = []

    for r, rep, jc_rep, g_rep in zip(records, reps, jc_reps, gain_reps):
        sel_init = list(rep["selected"])
        sel_jc = list(jc_rep["selected"])
        sel_g = list(g_rep["selected"])
        rem_idx = r.get("removed_gold_idx")
        excl = set(r["docs"])
        if r["recovery_status"] == "unrecoverable":
            excl |= set(unrec_excl[r["id"]])

        if r["recovery_status"] == "recoverable_missing" and rem_idx is not None and rem_idx in sel_init[:2]:
            replaced_in_top2 += 1
            if r.get("titles") and str(r["titles"][rem_idx]) == str(r.get("removed_gold_title")):
                title_leak_hits += 1

        q_suff = _query_for(r, sel_init)
        hits_suff = corpus_bm25.search(q_suff, top_k=top_k, exclude_docs=excl)
        new_suff = [d for d, _ in hits_suff]
        if r["recovery_status"] == "unrecoverable":
            forbidden = set(unrec_excl[r["id"]])
            unrec_leak_hits += sum(1 for d in new_suff if d in forbidden)

        # Simulate what exp-v2's unsynced title bug would have hit on the exact same sel_init.
        if r["recovery_status"] == "recoverable_missing":
            q_bug = _query_for(r, sel_init, use_unsynced_bug=True)
            bug_docs = [d for d, _ in corpus_bm25.search(q_bug, top_k=top_k, exclude_docs=excl)]
            sim_old_bug_hits.append(float(r.get("removed_gold_text") in bug_docs))

        q_jc = _query_for(r, sel_jc)
        new_jc = new_suff if q_jc == q_suff else [d for d, _ in corpus_bm25.search(q_jc, top_k=top_k, exclude_docs=excl)]
        q_g = _query_for(r, sel_g)
        new_g = new_suff if q_g == q_suff else [d for d, _ in corpus_bm25.search(q_g, top_k=top_k, exclude_docs=excl)]

        er = dict(r)
        er["docs"] = list(r["docs"]) + new_suff
        ext_records.append(er)

        jr = dict(r)
        jr["docs"] = list(r["docs"]) + new_jc
        jc_ext_records.append(jr)

        gr = dict(r)
        gr["docs"] = list(r["docs"]) + new_g
        gain_ext_records.append(gr)

        state.append({
            "r": r, "rep": rep, "jc_rep": jc_rep, "g_rep": g_rep,
            "ext_docs": er["docs"], "new_suff": new_suff,
            "jc_ext_docs": jr["docs"], "new_jc": new_jc,
            "g_ext_docs": gr["docs"], "new_g": new_g,
            "same_jc": (new_jc == new_suff),
        })

    if unrec_leak_hits != 0:
        raise AssertionError(f"Unrecoverable items leaked {unrec_leak_hits} paired gold paragraphs!")
    if title_leak_hits != 0:
        raise AssertionError(f"Deleted gold title leaked on {title_leak_hits} items!")

    ext_trajs = run_closed_pool_batch(ext_records, model, tok, mode="cond_dual", max_passages=max_p, max_length=max_l, batch_size=bs)
    # Run jc_ext only for items whose expanded docs actually differ from suff_stop!
    diff_jc_idxs = [i for i, st in enumerate(state) if not st["same_jc"]]
    jc_ext_trajs = list(ext_trajs)
    if diff_jc_idxs:
        sub_t = run_closed_pool_batch([jc_ext_records[i] for i in diff_jc_idxs], model, tok, mode="cond_dual", max_passages=max_p, max_length=max_l, batch_size=bs)
        for i, t in zip(diff_jc_idxs, sub_t):
            jc_ext_trajs[i] = t
    # Reuse gain_ext trajectories across dual models for the exact same (dataset, query_mode) (#10).
    if gain_ext_key in gain_ext_cache:
        gain_ext_trajs = gain_ext_cache[gain_ext_key]
    else:
        gain_ext_trajs = run_closed_pool_batch(gain_ext_records, gain_model, tok, mode="cond_gain", max_passages=max_p, max_length=max_l, batch_size=bs)
        gain_ext_cache[gain_ext_key] = gain_ext_trajs

    entries = []
    for st, ext_tr, jc_ext_tr, g_ext_tr, orc_tr in zip(state, ext_trajs, jc_ext_trajs, gain_ext_trajs, cached_orc_trajs):
        r = st["r"]
        rep, jc_rep, g_rep = st["rep"], st["jc_rep"], st["g_rep"]
        after_rep = replay_trajectory(ext_tr, "suff_stop", threshold=tau, max_passages=max_p)
        jc_after_rep = replay_trajectory(jc_ext_tr, "joint_conflict_stop", threshold=jc_ts, gain_threshold=jc_gg, max_passages=max_p)
        g_after_rep = replay_trajectory(g_ext_tr, "gain_stop", threshold=gain_tau, max_passages=max_p)
        orc_rep = replay_trajectory(orc_tr, "suff_stop", threshold=tau, max_passages=max_p)

        init_t = [r["docs"][j] for j in rep["selected"]]
        after_t = [st["ext_docs"][j] for j in after_rep["selected"]]
        jc_init_t = [r["docs"][j] for j in jc_rep["selected"]]
        jc_after_t = [st["jc_ext_docs"][j] for j in jc_after_rep["selected"]]
        g_init_t = [r["docs"][j] for j in g_rep["selected"]]
        g_after_t = [st["g_ext_docs"][j] for j in g_after_rep["selected"]]
        orc_new = [r["removed_gold_text"]] if r["recovery_status"] == "recoverable_missing" and r.get("removed_gold_text") else []
        orc_docs = list(r["docs"]) + orc_new
        orc_t = [orc_docs[j] for j in orc_rep["selected"]]

        fg = set(r["full_gold_texts"])
        removed = r.get("removed_gold_text")
        is_ans = bool(r.get("is_answerable", True))

        entries.append({
            "id": str(r["id"]), "cluster_id": str(r["cluster_id"]), "hops": int(r["hops"]),
            "is_answerable": is_ans, "recovery_status": r["recovery_status"],
            "suff_trigger": bool(rep["budget_exhausted"]),
            "jc_trigger": bool(jc_rep["budget_exhausted"]),
            "gain_trigger": bool(g_rep["budget_exhausted"]),
            "bm25_hit_removed_gold": bool(removed in st["new_suff"]) if removed else False,
            "jc_bm25_hit_removed_gold": bool(removed in st["new_jc"]) if removed else False,
            "gain_bm25_hit_removed_gold": bool(removed in st["new_g"]) if removed else False,
            "after_selected_removed_gold": bool(removed in after_t) if removed else False,
            "jc_selected_removed_gold": bool(removed in jc_after_t) if removed else False,
            "gain_selected_removed_gold": bool(removed in g_after_t) if removed else False,
            "orc_selected_removed_gold": bool(removed in orc_t) if removed else False,
            "init_f1": float(paragraph_set_f1(init_t, fg)) if is_ans else 0.0,
            "after_f1": float(paragraph_set_f1(after_t, fg)) if is_ans else 0.0,
            "jc_init_f1": float(paragraph_set_f1(jc_init_t, fg)) if is_ans else 0.0,
            "jc_after_f1": float(paragraph_set_f1(jc_after_t, fg)) if is_ans else 0.0,
            "gain_init_f1": float(paragraph_set_f1(g_init_t, fg)) if is_ans else 0.0,
            "gain_after_f1": float(paragraph_set_f1(g_after_t, fg)) if is_ans else 0.0,
            "orc_f1": float(paragraph_set_f1(orc_t, fg)) if is_ans else 0.0,
            "init_fcr": float(full_chain_recall(init_t, fg)) if is_ans else 0.0,
            "after_fcr": float(full_chain_recall(after_t, fg)) if is_ans else 0.0,
            "jc_init_fcr": float(full_chain_recall(jc_init_t, fg)) if is_ans else 0.0,
            "jc_after_fcr": float(full_chain_recall(jc_after_t, fg)) if is_ans else 0.0,
            "gain_init_fcr": float(full_chain_recall(g_init_t, fg)) if is_ans else 0.0,
            "gain_after_fcr": float(full_chain_recall(g_after_t, fg)) if is_ans else 0.0,
            "orc_fcr": float(full_chain_recall(orc_t, fg)) if is_ans else 0.0,
            "init_calls": int(rep["calls"]), "extra_calls": int(after_rep["calls"]),
            "jc_init_calls": int(jc_rep["calls"]), "jc_extra_calls": int(jc_after_rep["calls"]),
            "gain_init_calls": int(g_rep["calls"]), "gain_extra_calls": int(g_after_rep["calls"]),
            "orc_calls": int(orc_rep["calls"]),
            "init_selected_texts": init_t, "after_selected_texts": after_t,
            "jc_init_selected_texts": jc_init_t, "jc_after_selected_texts": jc_after_t,
            "gain_init_selected_texts": g_init_t, "gain_after_selected_texts": g_after_t,
            "orc_selected_texts": orc_t,
        })

    n_all = len(entries)
    n_suff_mix = sum(1 for e in entries if e["suff_trigger"])
    ans_idxs = [i for i, e in enumerate(entries) if e["is_answerable"]]
    n_suff_ans = sum(1 for i in ans_idxs if entries[i]["suff_trigger"])
    r_seeds = list(ev["recovery_random_seeds"])
    rand_mix_by_seed, rand_ans_by_seed = {}, {}
    for rs in r_seeds:
        pick_mix = set(random.Random(rs).sample(range(n_all), n_suff_mix))
        rand_mix_by_seed[str(rs)] = [i in pick_mix for i in range(n_all)]
        pick_ans = set(random.Random(rs + 5000).sample(ans_idxs, n_suff_ans))
        rand_ans_by_seed[str(rs)] = [i in pick_ans for i in range(n_all)]
    for i, e in enumerate(entries):
        e["rand_mix_s0"] = rand_mix_by_seed[str(r_seeds[0])][i]
        e["rand_ans_s0"] = rand_ans_by_seed[str(r_seeds[0])][i]
        e["rand_mix_flags"] = [rand_mix_by_seed[str(rs)][i] for rs in r_seeds]
        e["rand_ans_flags"] = [rand_ans_by_seed[str(rs)][i] for rs in r_seeds]

    def _agg(flags, init_f1_k="init_f1", after_f1_k="after_f1", init_fcr_k="init_fcr", after_fcr_k="after_fcr", init_c_k="init_calls", extra_c_k="extra_calls", sel_rem_k="after_selected_removed_gold", bm_hit_k="bm25_hit_removed_gold", use_oracle=False):
        f1s, fcrs, calls_m, calls_a = [], [], [], []
        by_st = defaultdict(list)
        for e, trg in zip(entries, flags):
            c = e[init_c_k] + (e[extra_c_k] if trg else 0)
            calls_m.append(c)
            by_st[e["recovery_status"]].append(float(trg))
            if e["is_answerable"]:
                calls_a.append(c)
                f1s.append(e[after_f1_k] if trg else e[init_f1_k])
                fcrs.append(e[after_fcr_k] if trg else e[init_fcr_k])
        return {
            "ans_para_f1": float(np.mean(f1s)), "ans_fcr": float(np.mean(fcrs)),
            "avg_calls_mix": float(np.mean(calls_m)), "avg_calls_ans": float(np.mean(calls_a)),
            "trigger_rate_mix": float(np.mean([float(x) for x in flags])),
            "by_status_trigger": {k: float(np.mean(v)) for k, v in sorted(by_st.items())},
            "funnel": five_stage_recovery_funnel(entries, flags, use_oracle=use_oracle, after_fcr_key=after_fcr_k, init_fcr_key=init_fcr_k, sel_removed_key=sel_rem_k, bm25_hit_key=bm_hit_k),
        }

    miss_entries = [e for e in entries if e["recovery_status"] == "recoverable_missing"]
    pols = {
        "never_retrieve": _agg([False] * n_all),
        "always_retrieve": _agg([True] * n_all),
        "sufficiency_triggered": _agg([e["suff_trigger"] for e in entries]),
        "joint_conflict_triggered": _agg([e["jc_trigger"] for e in entries], "jc_init_f1", "jc_after_f1", "jc_init_fcr", "jc_after_fcr", "jc_init_calls", "jc_extra_calls", "jc_selected_removed_gold", "jc_bm25_hit_removed_gold"),
        "gain_triggered": _agg([e["gain_trigger"] for e in entries], "gain_init_f1", "gain_after_f1", "gain_init_fcr", "gain_after_fcr", "gain_init_calls", "gain_extra_calls", "gain_selected_removed_gold", "gain_bm25_hit_removed_gold"),
        "oracle_retrieval": _agg([e["suff_trigger"] for e in entries], "init_f1", "orc_f1", "init_fcr", "orc_fcr", "init_calls", "orc_calls", "orc_selected_removed_gold", "bm25_hit_removed_gold", use_oracle=True),
        "random_matched_mix_5seed": {
            "ans_para_f1": float(np.mean([_agg(rand_mix_by_seed[str(s)])["ans_para_f1"] for s in r_seeds])),
            "ans_fcr": float(np.mean([_agg(rand_mix_by_seed[str(s)])["ans_fcr"] for s in r_seeds])),
            "avg_calls_ans": float(np.mean([_agg(rand_mix_by_seed[str(s)])["avg_calls_ans"] for s in r_seeds])),
        },
        "random_matched_ans_5seed": {
            "ans_para_f1": float(np.mean([_agg(rand_ans_by_seed[str(s)])["ans_para_f1"] for s in r_seeds])),
            "ans_fcr": float(np.mean([_agg(rand_ans_by_seed[str(s)])["ans_fcr"] for s in r_seeds])),
            "avg_calls_ans": float(np.mean([_agg(rand_ans_by_seed[str(s)])["avg_calls_ans"] for s in r_seeds])),
        },
    }
    ans_ids = [e["cluster_id"] for e in entries if e["is_answerable"]]
    suff_f1_a = [e["after_f1"] if e["suff_trigger"] else e["init_f1"] for e in entries if e["is_answerable"]]
    rmix_f1_a = [float(np.mean([e["after_f1"] if rand_mix_by_seed[str(s)][i] else e["init_f1"] for s in r_seeds])) for i, e in enumerate(entries) if e["is_answerable"]]
    rans_f1_a = [float(np.mean([e["after_f1"] if rand_ans_by_seed[str(s)][i] else e["init_f1"] for s in r_seeds])) for i, e in enumerate(entries) if e["is_answerable"]]
    summary = {
        "n_total": n_all, "n_answerable": len(ans_idxs), "n_missing": len(miss_entries),
        "replaced_slot_in_init_top2_count": int(replaced_in_top2),
        "simulated_old_buggy_bm25_hit_rate": float(np.mean(sim_old_bug_hits)) if sim_old_bug_hits else 0.0,
        "title_leak_hits": int(title_leak_hits), "unrec_leak_hits": int(unrec_leak_hits),
        "question_only_bm25": bool(question_only_bm25),
        "bm25_removed_gold_hit_rate": float(np.mean([e["bm25_hit_removed_gold"] for e in miss_entries])) if miss_entries else 0.0,
        "policies": pols,
        "bootstrap_cis": {
            "suff_vs_rand_mix_5seed": paired_bootstrap_ci(suff_f1_a, rmix_f1_a, ans_ids, n_resamples=ev["bootstrap_resamples"], seed=ev["bootstrap_seed"]),
            "suff_vs_rand_ans_5seed": paired_bootstrap_ci(suff_f1_a, rans_f1_a, ans_ids, n_resamples=ev["bootstrap_resamples"], seed=ev["bootstrap_seed"]),
        },
    }
    return summary, entries


def cmd_eval_recovery(cfg, out, force=False, cfg_path=None):
    import torch

    meta_path = out / "recovery_summary.meta.json"
    eval_closed_sha = _sha256_file(out / "eval_closed_summary.json")
    expected_meta = {"source_sha256": _source_digests(cfg_path), "splits_summary_sha256": _splits_sha(out), "eval_closed_sha256": eval_closed_sha}
    if (out / "recovery_summary.json").is_file() and not force:
        _verify_cache_meta(meta_path, expected_meta, "eval_recovery")
        print("SKIP eval_recovery (cache verified)", flush=True)
        return

    tr, ev = cfg["training"], cfg["eval"]
    max_p, max_l, bs = tr["max_passages"], tr["max_length"], int(ev["inference_batch_size"])
    eval_closed = json.loads((out / "eval_closed_summary.json").read_text(encoding="utf-8"))
    hp_eval = _read_jsonl(out / "splits/eval_hotpot.jsonl")
    mq_ans = _read_jsonl(out / "splits/eval_musique_ans.jsonl")
    mq_unans = _read_jsonl(out / "splits/eval_musique_unans.jsonl")

    # Build missing records ONLY on answerable splits so MuSiQue has exact 250/500 missing (fixes M1).
    hp_bm25, hp_docs, hp_d2t = build_split_corpus_with_titles(hp_eval)
    mq_bm25, mq_docs, mq_d2t = build_split_corpus_with_titles(mq_ans + mq_unans)
    hp_rec = make_recovery_records(hp_eval, hp_docs, seed=42, missing_frac=ev["recovery_missing_frac"], doc_to_title=hp_d2t)
    mq_ans_rec = make_recovery_records(mq_ans, mq_docs, seed=42, missing_frac=ev["recovery_missing_frac"], doc_to_title=mq_d2t)
    mq_unans_rec = []
    for r in mq_unans:
        nr = dict(r)
        nr["full_gold_texts"] = []
        nr["recovery_status"] = "unrecoverable"
        mq_unans_rec.append(nr)
    mq_rec = mq_ans_rec + mq_unans_rec

    ans_by_id = {r["id"]: [r["docs"][g] for g in r["gold"]] for r in mq_ans}
    unrec_excl = {r["id"]: ans_by_id[r["id"]] for r in mq_unans if r["id"] in ans_by_id and ans_by_id[r["id"]]}
    if len(unrec_excl) != len(mq_unans):
        raise AssertionError(f"Incomplete unrecoverable exclusions: {len(unrec_excl)} != {len(mq_unans)}")

    gain_tag = "cond_gain_only_s42"
    gain_tau = eval_closed[gain_tag]["adaptive"]["threshold"]
    gain_model, gain_tok = load_selector(str(out / "models" / gain_tag), None, mode="gain_only", local_only=True, is_trained_checkpoint=True)
    gain_model.cuda().eval()

    # Pre-compute gain-only initial trajectories ONCE per dataset (M10: saves duplicate passes).
    cached_gain_init = {
        "eval_hotpot": run_closed_pool_batch(hp_rec, gain_model, gain_tok, mode="cond_gain", max_passages=max_p, max_length=max_l, batch_size=bs),
        "eval_musique": run_closed_pool_batch(mq_rec, gain_model, gain_tok, mode="cond_gain", max_passages=max_p, max_length=max_l, batch_size=bs),
    }

    rec_dir = out / "recovery"
    rec_dir.mkdir(parents=True, exist_ok=True)
    all_summary = {}
    gain_ext_cache = {}

    for tag in ("cond_dual_s42", "cond_dual_errpref_perm_s42"):
        if tag not in eval_closed:
            continue
        tau = eval_closed[tag]["adaptive"]["threshold"]
        jc = eval_closed[tag]["same_traj_policies"]["joint_conflict_stop"]
        model, tok = load_selector(str(out / "models" / tag), None, mode="dual", local_only=True, is_trained_checkpoint=True)
        model.cuda().eval()
        all_summary[tag] = {}
        for dname, recs, bm25, uex in [("eval_hotpot", hp_rec, hp_bm25, None), ("eval_musique", mq_rec, mq_bm25, unrec_excl)]:
            init_t = run_closed_pool_batch(recs, model, tok, mode="cond_dual", max_passages=max_p, max_length=max_l, batch_size=bs)
            # Only re-run Oracle on recoverable_missing items; reuse init_t for unchanged pools (#5).
            miss_idxs = [i for i, r in enumerate(recs) if r["recovery_status"] == "recoverable_missing" and r.get("removed_gold_text")]
            orc_t = list(init_t)
            if miss_idxs:
                orc_recs_sub = []
                for i in miss_idxs:
                    orr = dict(recs[i])
                    orr["docs"] = list(recs[i]["docs"]) + [recs[i]["removed_gold_text"]]
                    orc_recs_sub.append(orr)
                orc_sub_t = run_closed_pool_batch(orc_recs_sub, model, tok, mode="cond_dual", max_passages=max_p, max_length=max_l, batch_size=bs)
                for i, t in zip(miss_idxs, orc_sub_t):
                    orc_t[i] = t

            s_full, ents_full = _run_recovery_for_config(
                recs, bm25, model, tok, tau, jc["tau_suff"], jc["gamma_gain"],
                gain_model, gain_tau, ev, tr,
                init_t, cached_gain_init[dname], orc_t,
                gain_ext_cache, (dname, False),
                unrec_excl=uex, question_only_bm25=False,
            )
            all_summary[tag][dname] = s_full
            _write_json(rec_dir / f"{tag}__{dname}.json", ents_full)
            if tag == "cond_dual_s42":
                s_q, _ = _run_recovery_for_config(
                    recs, bm25, model, tok, tau, jc["tau_suff"], jc["gamma_gain"],
                    gain_model, gain_tau, ev, tr,
                    init_t, cached_gain_init[dname], orc_t,
                    gain_ext_cache, (dname, True),
                    unrec_excl=uex, question_only_bm25=True,
                )
                all_summary[tag][f"{dname}_question_only"] = s_q
        del model
        torch.cuda.empty_cache()

    del gain_model
    torch.cuda.empty_cache()
    _write_json(out / "recovery_summary.json", all_summary)
    _write_json(meta_path, expected_meta)
    print(f"EVAL RECOVERY COMPLETE (hp_miss={sum(1 for r in hp_rec if r['recovery_status']=='recoverable_missing')}, mq_miss={sum(1 for r in mq_ans_rec if r['recovery_status']=='recoverable_missing')})", flush=True)


def cmd_eval_pruning(cfg, out, force=False, cfg_path=None):
    """Evaluate 1-pass ft_indep Top-M coarse pruning using full_ranking (fixes H1)."""
    import torch

    meta_path = out / "pruning_summary.meta.json"
    expected_meta = {"source_sha256": _source_digests(cfg_path), "splits_summary_sha256": _splits_sha(out), "eval_closed_sha256": _sha256_file(out / "eval_closed_summary.json")}
    if (out / "pruning_summary.json").is_file() and not force:
        _verify_cache_meta(meta_path, expected_meta, "eval_pruning")
        print("SKIP eval_pruning (cache verified)", flush=True)
        return

    tr, ev = cfg["training"], cfg["eval"]
    eval_closed = json.loads((out / "eval_closed_summary.json").read_text(encoding="utf-8"))
    cd_tau = eval_closed["cond_dual_s42"]["adaptive"]["threshold"]
    jc = eval_closed["cond_dual_s42"]["same_traj_policies"]["joint_conflict_stop"]
    cd_m, cd_tok = load_selector(str(out / "models/cond_dual_s42"), None, mode="dual", local_only=True, is_trained_checkpoint=True)
    cd_m.cuda().eval()

    pruning_res = {}
    for top_m in ev["pruning_top_m"]:
        top_m = int(top_m)
        pruning_res[f"top_{top_m}"] = {}
        for sp in EVAL_SPLITS:
            recs = _read_jsonl(out / f"splits/{sp}.jsonl")
            ind_trajs = json.loads((out / "trajs/ft_indep_s42" / f"{sp}.json").read_text(encoding="utf-8"))
            pruned_recs, gold_kept = [], []
            for r, it in zip(recs, ind_trajs):
                ranked_idx = it.get("full_ranking") or [st["chosen"] for st in it["steps"]]
                keep = ranked_idx[:top_m]
                expected_k = min(top_m, len(r["docs"]))
                if len(keep) != expected_k:
                    raise AssertionError(f"Pruning Top-{top_m} got {len(keep)} docs, expected {expected_k} on {sp}/{r['id']}")
                pr = dict(r)
                pr["docs"] = [r["docs"][j] for j in keep]
                old_to_new = {old: ni for ni, old in enumerate(keep)}
                pr["gold"] = sorted(old_to_new[g] for g in r["gold"] if g in old_to_new)
                pruned_recs.append(pr)
                gold_kept.append(float(len(pr["gold"]) == len(r["gold"])))

            trajs = run_closed_pool_batch(pruned_recs, cd_m, cd_tok, mode="cond_dual", max_passages=min(tr["max_passages"], top_m), max_length=tr["max_length"], batch_size=int(ev["inference_batch_size"]))
            out_sp = {"gold_chain_retained_rate": float(np.mean(gold_kept)), "avg_pruned_pool_size": float(np.mean([len(p["docs"]) for p in pruned_recs]))}
            for pname, pfn in [
                ("suff_stop", lambda t: replay_trajectory(t, "suff_stop", threshold=cd_tau, max_passages=min(tr["max_passages"], top_m))),
                ("joint_conflict_stop", lambda t: replay_trajectory(t, "joint_conflict_stop", threshold=jc["tau_suff"], gain_threshold=jc["gamma_gain"], max_passages=min(tr["max_passages"], top_m))),
            ]:
                f1_s, fcr_s, calls_s = [], [], []
                for r_orig, pr, tr_i in zip(recs, pruned_recs, trajs):
                    rep = pfn(tr_i)
                    sel_d = [pr["docs"][j] for j in rep["selected"]]
                    gold_d = [r_orig["docs"][g] for g in r_orig["gold"]]
                    f1_s.append(paragraph_set_f1(sel_d, gold_d))
                    fcr_s.append(full_chain_recall(sel_d, gold_d))
                    calls_s.append(len(r_orig["docs"]) + rep["calls"])
                out_sp[pname] = {"para_f1": float(np.mean(f1_s)), "full_chain_recall": float(np.mean(fcr_s)), "avg_total_calls_incl_coarse": float(np.mean(calls_s))}
            pruning_res[f"top_{top_m}"][sp] = out_sp

    del cd_m
    torch.cuda.empty_cache()
    _write_json(out / "pruning_summary.json", pruning_res)
    _write_json(meta_path, expected_meta)
    print("EVAL PRUNING COMPLETE (full_ranking verified)", flush=True)


def _run_lm_batch_gen(model_path, conditions, rcfg, checkpoint_path=None):
    """Batched greedy generation with descending lengths, add_special_tokens=False, OOM backoff & signed ckpt."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys_prompt = rcfg["system_prompt"]
    ckpt_sig = {
        "model_path": str(model_path),
        "system_prompt": str(sys_prompt),
        "max_context_tokens": int(rcfg["max_context_tokens"]),
        "max_new_tokens": int(rcfg["max_new_tokens"]),
        "do_sample": bool(rcfg["do_sample"]),
    }
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    lm = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    lm.eval()

    ckpt_fh = None
    try:
        unique_prompts, unique_tok_counts, unique_ev_trunc = {}, {}, {}
        for _, _, items in conditions:
            for r, sel_texts, *_ in items:
                key = hashlib.sha1((r["q"] + "\0" + "\1".join(sel_texts)).encode("utf-8")).hexdigest()
                if key not in unique_prompts:
                    ptxt, n_tok, was_trunc = _build_protected_prompt(tok, sys_prompt, r["q"], sel_texts, rcfg["max_context_tokens"])
                    unique_prompts[key] = ptxt
                    unique_tok_counts[key] = n_tok
                    unique_ev_trunc[key] = was_trunc

        pred_cache = {}
        ckpt_meta = Path(checkpoint_path).with_suffix(".meta.json") if checkpoint_path else None
        if checkpoint_path:
            cp = Path(checkpoint_path)
            valid_sig = False
            if cp.is_file() and ckpt_meta.is_file():
                try:
                    valid_sig = (json.loads(ckpt_meta.read_text(encoding="utf-8")) == ckpt_sig)
                except Exception:
                    valid_sig = False
            if cp.is_file() and not valid_sig:
                print(f"  Checkpoint signature mismatch for {cp}; discarding stale cache.", flush=True)
                cp.unlink()
            if cp.is_file() and valid_sig:
                repaired_lines = []
                had_torn = False
                for raw_line in cp.read_bytes().splitlines():
                    if not raw_line.strip():
                        continue
                    try:
                        s_line = raw_line.decode("utf-8")
                        row = json.loads(s_line)
                        pred_cache[row["k"]] = (row["ans"], row["ms"], row["toks"], row["tr"])
                        repaired_lines.append(s_line)
                    except (UnicodeDecodeError, json.JSONDecodeError):
                        had_torn = True
                if had_torn:
                    print(f"  Recovered torn trailing line in {cp} ({len(repaired_lines)} valid rows kept).", flush=True)
                    cp.write_text("\n".join(repaired_lines) + ("\n" if repaired_lines else ""), encoding="utf-8")
                print(f"  Resumed {len(pred_cache)} cached prompt predictions from {cp}", flush=True)
            _write_json(ckpt_meta, ckpt_sig)

        # Sort DESCENDING by token count so peak-VRAM batch fails fast in minute 1 (fixes M5).
        keys = [k for k in sorted(unique_prompts.keys(), key=lambda k: unique_tok_counts[k], reverse=True) if k not in pred_cache]
        cur_bs = int(rcfg["batch_size"])
        idx = 0
        done_batches = 0
        t0 = time.monotonic()
        ckpt_fh = Path(checkpoint_path).open("a", encoding="utf-8") if checkpoint_path else None
        while idx < len(keys):
            bkeys = keys[idx:idx + cur_bs]
            try:
                # add_special_tokens=False prevents double-BOS on templates like Llama-3.1 (fixes M7).
                inp = tok([unique_prompts[k] for k in bkeys], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
                torch.cuda.synchronize()
                ts = time.monotonic()
                with torch.inference_mode():
                    gen = lm.generate(**inp, max_new_tokens=rcfg["max_new_tokens"], do_sample=rcfg["do_sample"], pad_token_id=tok.pad_token_id)
                torch.cuda.synchronize()
                per_ms = (time.monotonic() - ts) * 1000.0 / len(bkeys)
                ans_list = tok.batch_decode(gen[:, inp.input_ids.shape[1]:], skip_special_tokens=True)
                for k, ans in zip(bkeys, ans_list):
                    val = (ans.strip(), per_ms, unique_tok_counts[k], unique_ev_trunc[k])
                    pred_cache[k] = val
                    if ckpt_fh is not None:
                        ckpt_fh.write(json.dumps({"k": k, "ans": val[0], "ms": val[1], "toks": val[2], "tr": val[3]}, ensure_ascii=False) + "\n")
                idx += len(bkeys)
                done_batches += 1
                if ckpt_fh is not None and done_batches % 25 == 0:
                    ckpt_fh.flush()
                if done_batches % 50 == 0 or idx >= len(keys):
                    print(f"  Reader {idx}/{len(keys)} (bs={cur_bs}, {time.monotonic()-t0:.1f}s)", flush=True)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if cur_bs == 1:
                    raise
                cur_bs = max(1, cur_bs // 2)
                print(f"  OOM detected; backing off batch_size to {cur_bs}", flush=True)
    finally:
        if ckpt_fh is not None:
            ckpt_fh.flush()
            ckpt_fh.close()
        del lm
        torch.cuda.empty_cache()

    results, per_item_map = {}, {}
    for cname, s, items in conditions:
        ems, f1s, toks_l, calls_l, fc_items, n_tr = [], [], [], [], [], 0
        by_hop = defaultdict(lambda: {"em": [], "f1": [], "toks": []})
        saved = []
        for r, sel_texts, pre_ms, pre_calls, fcr in items:
            key = hashlib.sha1((r["q"] + "\0" + "\1".join(sel_texts)).encode("utf-8")).hexdigest()
            pred, r_ms, r_tok, ev_tr = pred_cache[key]
            em = exact_match(pred, r["answers"])
            tf1 = token_f1(pred, r["answers"])
            ems.append(em)
            f1s.append(tf1)
            toks_l.append(r_tok)
            calls_l.append(pre_calls)
            if ev_tr:
                n_tr += 1
            fc_items.append({"complete": fcr >= 1.0, "correct": em >= 1.0})
            h = str(r["hops"])
            by_hop[h]["em"].append(em)
            by_hop[h]["f1"].append(tf1)
            by_hop[h]["toks"].append(r_tok)
            saved.append({"id": str(r["id"]), "cluster_id": str(r["cluster_id"]), "hops": int(r["hops"]), "em": em, "f1": tf1, "complete": bool(fcr >= 1.0), "evidence_truncated": bool(ev_tr), "tokens": r_tok, "calls": int(pre_calls), "pred": pred})
        results.setdefault(s, {})[cname] = {
            "n": len(items), "em": float(np.mean(ems)), "token_f1": float(np.mean(f1s)),
            "avg_reader_tokens": float(np.mean(toks_l)), "avg_calls": float(np.mean(calls_l)),
            "n_truncated_items": n_tr,
            "four_cell": four_cell_decomposition(fc_items),
            "by_hop": {h: {"n": len(d["em"]), "em": float(np.mean(d["em"])), "token_f1": float(np.mean(d["f1"]))} for h, d in sorted(by_hop.items())},
        }
        per_item_map[f"{s}__{cname}"] = saved
    return {"n_unique_prompts": len(unique_prompts), "n_truncated_unique": sum(1 for v in unique_ev_trunc.values() if v), "results": results}, per_item_map


def _build_closed_reader_conditions(cfg, out, eval_closed, split_list, cond_filter=None):
    tr = cfg["training"]
    conditions = []
    for s in split_list:
        recs = _read_jsonl(out / f"splits/{s}.jsonl")

        def _add(cname, items):
            if cond_filter is None or cname in cond_filter:
                conditions.append((cname, s, items))

        _add("no_evidence", [(r, [], 0.0, 0, 0.0) for r in recs])
        _add("gold_oracle", [(r, [r["docs"][g] for g in r["gold"]], 0.0, 0, 1.0) for r in recs])

        def _from_traj(tag, cname, policy, thr=0.5, fk=2, gthr=None, meta=None):
            if tag not in eval_closed:
                return
            trajs = json.loads((out / "trajs" / tag / f"{s}.json").read_text(encoding="utf-8"))
            items = []
            for r, tr_i in zip(recs, trajs):
                rep = replay_trajectory(tr_i, policy, threshold=thr, fixed_k=fk, max_passages=tr["max_passages"], gain_threshold=gthr, meta_model=meta)
                items.append((r, [r["docs"][j] for j in rep["selected"]], rep["ms"], rep["calls"], full_chain_recall(rep["selected"], r["gold"])))
            _add(cname, items)

        _from_traj("ft_indep_s42", "ft_indep_k2", "fixed", fk=2)
        if "cond_gain_only_s42" in eval_closed:
            _from_traj("cond_gain_only_s42", "cond_gain_only_adaptive", "gain_stop", thr=eval_closed["cond_gain_only_s42"]["adaptive"]["threshold"])
        cd = eval_closed["cond_dual_s42"]
        _from_traj("cond_dual_s42", "cond_dual_k2", "fixed", fk=2)
        _from_traj("cond_dual_s42", "cond_dual_k3", "fixed", fk=3)
        _from_traj("cond_dual_s42", "cond_dual_adaptive", "suff_stop", thr=cd["adaptive"]["threshold"])
        jc = cd["same_traj_policies"]["joint_conflict_stop"]
        _from_traj("cond_dual_s42", "cond_dual_joint_conflict", "joint_conflict_stop", thr=jc["tau_suff"], gthr=jc["gamma_gain"])
        ms_mod = cd["same_traj_policies"]["meta_stopper"]["model"]
        _from_traj("cond_dual_s42", "cond_dual_meta_stopper", "meta_stopper", meta=ms_mod)
        for fam in ("cond_dual_errpref", "cond_dual_perm", "cond_dual_errpref_perm"):
            tag = f"{fam}_s42"
            if tag in eval_closed:
                _from_traj(tag, f"{fam}_adaptive", "suff_stop", thr=eval_closed[tag]["adaptive"]["threshold"])
    return conditions


def cmd_eval_reader(cfg, out, force=False, cfg_path=None):
    meta_path = out / "reader_summary.meta.json"
    expected_meta = {
        "source_sha256": _source_digests(cfg_path),
        "splits_summary_sha256": _splits_sha(out),
        "eval_closed_sha256": _sha256_file(out / "eval_closed_summary.json"),
        "recovery_sha256": _sha256_file(out / "recovery_summary.json") if (out / "recovery_summary.json").is_file() else None,
    }
    if (out / "reader_summary.json").is_file() and (out / "intervention_summary.json").is_file() and not force:
        _verify_cache_meta(meta_path, expected_meta, "eval_reader")
        print("SKIP eval_reader (cache verified)", flush=True)
        return

    tr, ev, rcfg = cfg["training"], cfg["eval"], cfg["reader"]
    eval_closed = json.loads((out / "eval_closed_summary.json").read_text(encoding="utf-8"))
    conditions = _build_closed_reader_conditions(cfg, out, eval_closed, EVAL_SPLITS)

    # Recovery reader conditions using each policy's OWN selected evidence and real calls (#12).
    rec_entries_map = {}
    for ds_rec, ds_sp in (("eval_hotpot", "eval_hotpot"), ("eval_musique", "eval_musique_ans")):
        ep = out / "recovery" / f"cond_dual_s42__{ds_rec}.json"
        if not ep.is_file():
            continue
        all_ents = json.loads(ep.read_text(encoding="utf-8"))
        rec_entries_map[ds_sp] = all_ents
        ans_ents = [e for e in all_ents if e["is_answerable"]]
        rmap = {r["id"]: r for r in _read_jsonl(out / f"splits/{ds_sp}.jsonl")}
        for pname, tfn, ik, ak, ifcr, afcr, ic_k, ec_k in [
            ("never_retrieve", lambda e: False, "init_selected_texts", "after_selected_texts", "init_fcr", "after_fcr", "init_calls", "extra_calls"),
            ("always_retrieve", lambda e: True, "init_selected_texts", "after_selected_texts", "init_fcr", "after_fcr", "init_calls", "extra_calls"),
            ("random_matched_mix", lambda e: e["rand_mix_s0"], "init_selected_texts", "after_selected_texts", "init_fcr", "after_fcr", "init_calls", "extra_calls"),
            ("random_matched_ans", lambda e: e["rand_ans_s0"], "init_selected_texts", "after_selected_texts", "init_fcr", "after_fcr", "init_calls", "extra_calls"),
            ("gain_triggered", lambda e: e["gain_trigger"], "gain_init_selected_texts", "gain_after_selected_texts", "gain_init_fcr", "gain_after_fcr", "gain_init_calls", "gain_extra_calls"),
            ("sufficiency_triggered", lambda e: e["suff_trigger"], "init_selected_texts", "after_selected_texts", "init_fcr", "after_fcr", "init_calls", "extra_calls"),
            ("joint_conflict_triggered", lambda e: e["jc_trigger"], "jc_init_selected_texts", "jc_after_selected_texts", "jc_init_fcr", "jc_after_fcr", "jc_init_calls", "jc_extra_calls"),
            ("oracle_retrieval", lambda e: e["suff_trigger"], "init_selected_texts", "orc_selected_texts", "init_fcr", "orc_fcr", "init_calls", "orc_calls"),
        ]:
            items = []
            for e in ans_ents:
                trg = tfn(e)
                pol_calls = int(e[ic_k]) + (int(e[ec_k]) if trg else 0)
                items.append((rmap[e["id"]], e[ak] if trg else e[ik], 0.0, pol_calls, e[afcr] if trg else e[ifcr]))
            conditions.append((f"rec_{pname}", ds_sp, items))

    # Counterfactual 360x6 interventions with exact per-condition completeness (fixes H3).
    rng_i = random.Random(42)
    cf_subsets = []
    for sp, n_pick, filter_fn in [
        ("eval_hotpot", int(ev["intervention_hp"]), lambda r: True),
        ("eval_musique_ans", int(ev["intervention_mq_34hop"]), lambda r: r["hops"] >= 3),
        ("eval_twowiki", 9999, lambda r: r["hops"] == 4),
    ]:
        recs = _read_jsonl(out / f"splits/{sp}.jsonl")
        trajs = json.loads((out / "trajs/cond_dual_s42" / f"{sp}.json").read_text(encoding="utf-8"))
        cand = [(r, t) for r, t in zip(recs, trajs) if filter_fn(r)]
        rng_i.shuffle(cand)
        sel = cand[:n_pick]
        cf_items = build_counterfactual_interventions([x[0] for x in sel], [x[1] for x in sel], eval_closed["cond_dual_s42"]["adaptive"]["threshold"], max_passages=tr["max_passages"], seed=42)
        rmap = {r["id"]: r for r, _ in sel}
        for cname in ("no_evidence", "dual_early_stop", "dual_continued_k5", "gold_full", "gold_minus_one", "gold_swapped_distractor"):
            conditions.append((f"cf_{cname}", f"cf_{sp}", [(rmap[c["id"]], c["evidence"][cname], 0.0, 0, _cf_is_complete(c, cname)) for c in cf_items]))
        cf_subsets.append((sp, cf_items))

    ckpt = out / "reader_preds_ckpt.jsonl"
    if force and ckpt.exists():
        ckpt.unlink()
    summary, per_item_map = _run_lm_batch_gen(cfg["models"]["reader_local_path"], conditions, rcfg, checkpoint_path=ckpt)

    interventions = {}
    for sp, cf_items in cf_subsets:
        by_c = {c: [x["em"] for x in per_item_map[f"cf_{sp}__cf_{c}"]] for c in ("no_evidence", "dual_early_stop", "dual_continued_k5", "gold_full", "gold_minus_one", "gold_swapped_distractor")}
        interventions[sp] = {
            "n": len(cf_items),
            "ems": {k: float(np.mean(v)) for k, v in by_c.items()},
            "flips": {
                "early_to_continued_k5": compute_intervention_flips(by_c["dual_early_stop"], by_c["dual_continued_k5"]),
                "early_to_gold_full": compute_intervention_flips(by_c["dual_early_stop"], by_c["gold_full"]),
                "gold_full_to_minus_one": compute_intervention_flips(by_c["gold_full"], by_c["gold_minus_one"]),
                "gold_full_to_swapped": compute_intervention_flips(by_c["gold_full"], by_c["gold_swapped_distractor"]),
                "no_ev_to_early": compute_intervention_flips(by_c["no_evidence"], by_c["dual_early_stop"]),
            },
        }

    # Backfill stage-5 reader EM into 5-stage recovery funnels (fixes M2).
    funnel_full = {}
    for ds_sp, all_ents in rec_entries_map.items():
        funnel_full[ds_sp] = {}
        for pname, tfn, u_orc, afcr, ifcr, selk, bmk in [
            ("never_retrieve", lambda e: False, False, "after_fcr", "init_fcr", "after_selected_removed_gold", "bm25_hit_removed_gold"),
            ("always_retrieve", lambda e: True, False, "after_fcr", "init_fcr", "after_selected_removed_gold", "bm25_hit_removed_gold"),
            ("random_matched_mix", lambda e: e["rand_mix_s0"], False, "after_fcr", "init_fcr", "after_selected_removed_gold", "bm25_hit_removed_gold"),
            ("random_matched_ans", lambda e: e["rand_ans_s0"], False, "after_fcr", "init_fcr", "after_selected_removed_gold", "bm25_hit_removed_gold"),
            ("gain_triggered", lambda e: e["gain_trigger"], False, "gain_after_fcr", "gain_init_fcr", "gain_selected_removed_gold", "gain_bm25_hit_removed_gold"),
            ("sufficiency_triggered", lambda e: e["suff_trigger"], False, "after_fcr", "init_fcr", "after_selected_removed_gold", "bm25_hit_removed_gold"),
            ("joint_conflict_triggered", lambda e: e["jc_trigger"], False, "jc_after_fcr", "jc_init_fcr", "jc_selected_removed_gold", "jc_bm25_hit_removed_gold"),
            ("oracle_retrieval", lambda e: e["suff_trigger"], True, "orc_fcr", "init_fcr", "orc_selected_removed_gold", "bm25_hit_removed_gold"),
        ]:
            key = f"{ds_sp}__rec_{pname}"
            if key not in per_item_map:
                continue
            em_map = {x["id"]: x["em"] for x in per_item_map[key]}
            funnel_full[ds_sp][pname] = five_stage_recovery_funnel(
                all_ents, [tfn(e) for e in all_ents], reader_em_by_id=em_map,
                use_oracle=u_orc, after_fcr_key=afcr, init_fcr_key=ifcr, sel_removed_key=selk, bm25_hit_key=bmk,
            )

    pred_dir = out / "reader_preds"
    pred_dir.mkdir(parents=True, exist_ok=True)
    for k, v in per_item_map.items():
        _write_json(pred_dir / f"{k}.json", v)
    _write_json(out / "reader_summary.json", summary)
    _write_json(out / "intervention_summary.json", interventions)
    _write_json(out / "recovery_funnel_full.json", funnel_full)
    _write_json(meta_path, expected_meta)
    print(f"EVAL READER COMPLETE ({summary['n_unique_prompts']} unique prompts, {summary['n_truncated_unique']} truncated)", flush=True)


def cmd_eval_llm_selfcheck(cfg, out, force=False, cfg_path=None):
    """Fair Qwen2.5-7B prompted YES/NO self-check + TRUE live online batch_size=1 latency (fixes M6)."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    meta_path = out / "llm_selfcheck_pareto.meta.json"
    expected_meta = {"source_sha256": _source_digests(cfg_path), "splits_summary_sha256": _splits_sha(out), "eval_closed_sha256": _sha256_file(out / "eval_closed_summary.json")}
    if (out / "llm_selfcheck_pareto.json").is_file() and not force:
        _verify_cache_meta(meta_path, expected_meta, "eval_llm_selfcheck")
        print("SKIP eval_llm_selfcheck (cache verified)", flush=True)
        return

    tr, ev, rcfg = cfg["training"], cfg["eval"], cfg["reader"]
    eval_closed = json.loads((out / "eval_closed_summary.json").read_text(encoding="utf-8"))
    qpath = cfg["models"]["reader_local_path"]

    tok = AutoTokenizer.from_pretrained(qpath, padding_side="left")
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    yes_toks = tok.encode("YES", add_special_tokens=False)
    no_toks = tok.encode("NO", add_special_tokens=False)
    assert len(yes_toks) == 1 and len(no_toks) == 1 and yes_toks[0] != no_toks[0], f"Unexpected YES/NO tokenization: {yes_toks}, {no_toks}"
    yes_id, no_id = yes_toks[0], no_toks[0]
    lm = AutoModelForCausalLM.from_pretrained(qpath, dtype=torch.bfloat16, attn_implementation="sdpa").to("cuda")
    lm.eval()

    sc_sys = "You are verifying whether the retrieved evidence passages are sufficient to answer the question with certainty. Answer strictly YES or NO."

    def _score_p_yes(question, sel_texts):
        torch.cuda.synchronize()
        ts = time.monotonic()
        ptxt, n_tok, _ = _build_protected_selfcheck_prompt(tok, sc_sys, question, sel_texts, rcfg["max_context_tokens"])
        inp = tok(ptxt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            logits = lm(**inp).logits[0, -1]
            pair = torch.stack([logits[yes_id].float(), logits[no_id].float()])
            p_yes = float(torch.softmax(pair, dim=0)[0].item())
        torch.cuda.synchronize()
        return p_yes, (time.monotonic() - ts) * 1000.0, n_tok

    subsets = [
        ("eval_hotpot", int(ev["selfcheck_per_split"])),
        ("eval_musique_ans", int(ev["selfcheck_per_split"])),
        ("eval_twowiki", int(ev["selfcheck_per_split"])),
        ("eval_musique_unans", int(ev["selfcheck_unans"])),
    ]
    selfcheck_res = {}
    max_py_by_split = {}
    max_sd_by_split = {}
    cd_tau = eval_closed["cond_dual_s42"]["adaptive"]["threshold"]

    for sp, n_sub in subsets:
        recs = _read_jsonl(out / f"splits/{sp}.jsonl")
        trajs = json.loads((out / "trajs/cond_dual_s42" / f"{sp}.json").read_text(encoding="utf-8"))
        idxs = list(range(len(recs)))
        random.Random(42).shuffle(idxs)
        idxs = idxs[:n_sub]

        scored, y_true, y_p7b, y_psmall = [], [], [], []
        max_py_list, max_sd_list = [], []
        for i in idxs:
            r, tr_i = recs[i], trajs[i]
            sel, step_rows = [], []
            for st in tr_i["steps"][:tr["max_passages"]]:
                sel.append(st["chosen"])
                py, ms_s, n_tok = _score_p_yes(r["q"], [r["docs"][j] for j in sel])
                comp = full_chain_recall(sel, r["gold"]) if r.get("is_answerable", True) else 0.0
                y_true.append(comp)
                y_p7b.append(py)
                y_psmall.append(float(st["suff"]))
                step_rows.append({"chosen": st["chosen"], "p_yes": py, "ms": ms_s, "toks": n_tok, "suff": float(st["suff"]), "calls": st["calls"], "step_ms": st["step_ms"]})
            max_py_list.append(max(s["p_yes"] for s in step_rows))
            max_sd_list.append(max(s["suff"] for s in step_rows))
            scored.append({"id": str(r["id"]), "is_answerable": bool(r.get("is_answerable", True)), "gold": r["gold"], "steps": step_rows})
        max_py_by_split[sp] = max_py_list
        max_sd_by_split[sp] = max_sd_list

        # Matched cond_dual baseline on the EXACT same subset!
        cd_f1s, cd_fcrs, cd_prems, cd_rejs, cd_calls = [], [], [], [], []
        for row in scored:
            sel_k, calls_i, aff = [], 0, False
            for st in row["steps"]:
                sel_k.append(st["chosen"])
                calls_i += st["calls"]
                if st["suff"] >= cd_tau:
                    aff = True
                    break
            cd_calls.append(calls_i)
            if row["is_answerable"]:
                fcr_i = full_chain_recall(sel_k, row["gold"])
                cd_f1s.append(paragraph_set_f1(sel_k, row["gold"]))
                cd_fcrs.append(fcr_i)
                cd_prems.append(float(aff and fcr_i < 1.0))
            else:
                cd_rejs.append(float(not aff))

        sweep = []
        for th in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
            f1s, prems, fs_l, ms_tot, toks_tot = [], [], [], [], []
            for row in scored:
                sel_k, ms_i, tok_i, aff = [], 0.0, 0, False
                for st in row["steps"]:
                    sel_k.append(st["chosen"])
                    ms_i += st["ms"]
                    tok_i += st["toks"]
                    if st["p_yes"] >= th:
                        aff = True
                        break
                ms_tot.append(ms_i)
                toks_tot.append(tok_i)
                if row["is_answerable"]:
                    f1s.append(paragraph_set_f1(sel_k, row["gold"]))
                    prems.append(float(aff and full_chain_recall(sel_k, row["gold"]) < 1.0))
                else:
                    fs_l.append(float(aff))
            sweep.append({
                "threshold": th,
                "para_f1": float(np.mean(f1s)) if f1s else None,
                "premature_stop": float(np.mean(prems)) if prems else None,
                "false_sufficient_rate": float(np.mean(fs_l)) if fs_l else None,
                "rejection_rate": float(1.0 - np.mean(fs_l)) if fs_l else None,
                "avg_selfcheck_ms": float(np.mean(ms_tot)),
                "avg_selfcheck_tokens": float(np.mean(toks_tot)),
            })
        selfcheck_res[sp] = {
            "n": len(scored),
            "step_auroc_qwen7b": float(compute_auroc(y_true, y_p7b)) if len(set(y_true)) > 1 else None,
            "step_auroc_cond_dual": float(compute_auroc(y_true, y_psmall)) if len(set(y_true)) > 1 else None,
            "matched_cond_dual": {
                "threshold": float(cd_tau),
                "para_f1": float(np.mean(cd_f1s)) if cd_f1s else None,
                "fcr": float(np.mean(cd_fcrs)) if cd_fcrs else None,
                "premature_stop": float(np.mean(cd_prems)) if cd_prems else None,
                "rejection_rate": float(np.mean(cd_rejs)) if cd_rejs else None,
                "avg_calls": float(np.mean(cd_calls)),
            },
            "sweep": sweep,
        }

    # Cross-split MuSiQue answerable vs unanswerable AUROC (both models).
    yt_u = np.concatenate([np.ones(len(max_py_by_split["eval_musique_ans"]), dtype=int), np.zeros(len(max_py_by_split["eval_musique_unans"]), dtype=int)])
    cross_unans_auroc = {
        "qwen7b_max_p_yes": float(compute_auroc(yt_u, np.concatenate([max_py_by_split["eval_musique_ans"], max_py_by_split["eval_musique_unans"]]))),
        "cond_dual_max_suff": float(compute_auroc(yt_u, np.concatenate([max_sd_by_split["eval_musique_ans"], max_sd_by_split["eval_musique_unans"]]))),
    }

    # TRUE online interleaved batch_size=1 E2E latency across HP, MQ-Ans, and 2Wiki (n=100 each).
    latency = {"n_per_split": 100, "splits": {}}
    _score_p_yes("Warmup?", ["Warmup text."])
    ind_m, ind_tok = load_selector(str(out / "models/ft_indep_s42"), None, mode="indep", local_only=True, is_trained_checkpoint=True)
    cd_m, cd_tok = load_selector(str(out / "models/cond_dual_s42"), None, mode="dual", local_only=True, is_trained_checkpoint=True)
    ind_m.cuda().eval()
    cd_m.cuda().eval()
    jc = eval_closed["cond_dual_s42"]["same_traj_policies"]["joint_conflict_stop"]

    def _gen_one(q, sel_texts):
        torch.cuda.synchronize()
        ts = time.monotonic()
        ptxt, _, _ = _build_protected_prompt(tok, rcfg["system_prompt"], q, sel_texts, rcfg["max_context_tokens"])
        inp = tok(ptxt, return_tensors="pt", add_special_tokens=False).to("cuda")
        with torch.inference_mode():
            gen = lm.generate(**inp, max_new_tokens=rcfg["max_new_tokens"], do_sample=False, pad_token_id=tok.pad_token_id)
        _ = tok.decode(gen[0, inp.input_ids.shape[1]:], skip_special_tokens=True)
        torch.cuda.synchronize()
        return (time.monotonic() - ts) * 1000.0

    def _online_cond_dual(r, stop_kind):
        """True online step-by-step reranking stopping immediately when criterion fires."""
        docs, q = r["docs"], r["q"]
        selected, remaining = [], list(range(len(docs)))
        torch.cuda.synchronize()
        t0 = time.monotonic()
        prev_suff_hit = False
        for _ in range(min(tr["max_passages"], len(docs))):
            if not remaining:
                break
            pfx = format_selected(docs, selected)
            probs, *_ = score_pairs(cd_m, cd_tok, [(q, pfx, docs[j]) for j in remaining], tr["max_length"], batch_size=32)
            gains = probs[:, 0].tolist()
            bp = max(range(len(remaining)), key=lambda j: (gains[j], -remaining[j]))
            best_g = float(gains[bp])
            best_s = float(probs[bp, 1])
            if stop_kind == "joint_conflict" and prev_suff_hit:
                if best_g < jc["gamma_gain"]:
                    break
                prev_suff_hit = False
            selected.append(remaining[bp])
            remaining.remove(remaining[bp])
            if stop_kind == "suff_stop" and best_s >= cd_tau:
                break
            if stop_kind == "joint_conflict" and best_s >= jc["tau_suff"]:
                prev_suff_hit = True
            if stop_kind == "selfcheck_p05":
                py, _, _ = _score_p_yes(q, [docs[j] for j in selected])
                if py >= 0.5:
                    break
        torch.cuda.synchronize()
        return (time.monotonic() - t0) * 1000.0, [docs[j] for j in selected]

    for sp in ("eval_hotpot", "eval_musique_ans", "eval_twowiki"):
        recs = _read_jsonl(out / f"splits/{sp}.jsonl")[:100]
        res_sp = {"ft_indep_k2": [], "cond_dual_adaptive": [], "cond_dual_joint_conflict": [], "qwen7b_selfcheck_p05": []}
        for r in recs:
            tr_i = run_closed_pool_record(r, ind_m, ind_tok, mode="indep", max_passages=2, max_length=tr["max_length"])
            sel_i = [r["docs"][s["chosen"]] for s in tr_i["steps"][:2]]
            res_sp["ft_indep_k2"].append(tr_i["total_ms"] + _gen_one(r["q"], sel_i))

            ms_s, sel_s = _online_cond_dual(r, "suff_stop")
            res_sp["cond_dual_adaptive"].append(ms_s + _gen_one(r["q"], sel_s))

            ms_j, sel_j = _online_cond_dual(r, "joint_conflict")
            res_sp["cond_dual_joint_conflict"].append(ms_j + _gen_one(r["q"], sel_j))

            ms_q, sel_q = _online_cond_dual(r, "selfcheck_p05")
            res_sp["qwen7b_selfcheck_p05"].append(ms_q + _gen_one(r["q"], sel_q))
        latency["splits"][sp] = {k: percentile_summary(v) for k, v in res_sp.items()}

    del ind_m, cd_m, lm
    torch.cuda.empty_cache()
    _write_json(out / "llm_selfcheck_pareto.json", {
        "selfcheck": selfcheck_res,
        "musique_ans_vs_unans_auroc": cross_unans_auroc,
        "latency_b1": latency,
    })
    _write_json(meta_path, expected_meta)
    print("EVAL LLM SELF-CHECK + TRUE ONLINE E2E LATENCY COMPLETE", flush=True)


def cmd_eval_reader2(cfg, out, force=False, cfg_path=None):
    meta_path = out / "reader2_summary.meta.json"
    expected_meta = {"source_sha256": _source_digests(cfg_path), "splits_summary_sha256": _splits_sha(out), "eval_closed_sha256": _sha256_file(out / "eval_closed_summary.json")}
    if (out / "reader2_summary.json").is_file() and not force:
        prev = json.loads((out / "reader2_summary.json").read_text(encoding="utf-8"))
        if prev.get("status") == "completed":
            _verify_cache_meta(meta_path, expected_meta, "eval_reader2")
            print("SKIP eval_reader2 (cache verified)", flush=True)
            return

    cands = _resolve_reader2_candidates(cfg["models"])
    if not cands:
        _write_json(out / "reader2_summary.json", {
            "status": "skipped_missing_model",
            "expected_path": str(cfg["models"]["reader2_local_path"]),
            "fallback_path": str(cfg["models"].get("reader2_fallback_local_path", "")),
            "model_id": cfg["models"]["reader2"],
            "download_hint": f"modelscope download --model {cfg['models']['reader2']} --local_dir {cfg['models']['reader2_local_path']}",
        })
        print(f"SKIP eval_reader2: missing valid weights for {cfg['models']['reader2']}", flush=True)
        return

    eval_closed = json.loads((out / "eval_closed_summary.json").read_text(encoding="utf-8"))
    keep = {
        "no_evidence", "ft_indep_k2", "cond_gain_only_adaptive",
        "cond_dual_adaptive", "cond_dual_joint_conflict",
        "cond_dual_errpref_perm_adaptive", "gold_oracle",
    }
    conditions = _build_closed_reader_conditions(cfg, out, eval_closed, EVAL_SPLITS, cond_filter=keep)
    ckpt = out / "reader2_preds_ckpt.jsonl"
    if force and ckpt.exists():
        ckpt.unlink()

    last_err = None
    for r2_path, r2_name, is_fb in cands:
        try:
            summary, _ = _run_lm_batch_gen(str(r2_path), conditions, cfg["reader"], checkpoint_path=ckpt)
            summary["model_id"] = r2_name
            summary["used_fallback"] = bool(is_fb)
            summary["status"] = "completed"
            _write_json(out / "reader2_summary.json", summary)
            _write_json(meta_path, expected_meta)
            print(f"EVAL READER2 COMPLETE ({r2_name}, fallback={is_fb})", flush=True)
            return
        except Exception as exc:
            import torch

            last_err = repr(exc)
            torch.cuda.empty_cache()
            print(f"READER2 candidate {r2_name} failed ({last_err}); trying next candidate if available.", flush=True)
    raise RuntimeError(f"All reader2 candidates failed; last error: {last_err}")


def _mean_std(vals):
    arr = np.asarray(vals, dtype=float)
    return {"mean": float(np.mean(arr)), "std": float(np.std(arr)), "n": int(len(arr)), "values": [float(x) for x in arr]}


def cmd_summarize(cfg, out, cfg_path=None):
    tr, ev = cfg["training"], cfg["eval"]
    exp = out / "export"
    exp.mkdir(parents=True, exist_ok=True)
    eval_closed = json.loads((out / "eval_closed_summary.json").read_text(encoding="utf-8"))

    agg = {"frozen_gte": eval_closed.get("frozen_gte"), "families": {}}
    stop_attr_export = {}
    cal_abl_export = {}
    sweep_rows = []
    dev_grid_rows = []

    def _agg_split_metrics(dicts):
        keys = ("para_f1", "full_chain_recall", "avg_passages", "avg_calls", "affirmative_stop_rate", "budget_exhausted_rate", "premature_stop_rate", "false_sufficient_rate", "rejection_rate")
        res = {m: _mean_std([d[m] for d in dicts]) for m in keys if dicts[0].get(m) is not None}
        if dicts[0].get("by_hop"):
            res["by_hop"] = {
                h: {m: _mean_std([d["by_hop"][h][m] for d in dicts]) for m in ("para_f1", "full_chain_recall", "avg_passages", "premature_stop_rate")}
                for h in sorted(dicts[0]["by_hop"].keys())
            }
        return res

    for fam, mode, _ in ALL_FAMILIES:
        tags = [f"{fam}_s{s}" for s in tr["seeds"] if f"{fam}_s{s}" in eval_closed]
        if not tags:
            continue
        actual_seeds = [int(t.rsplit("_s", 1)[1]) for t in tags]
        f_agg = {"seeds": actual_seeds, "fixed": {}, "adaptive": None, "same_traj_policies": {}, "paired_sufficiency": {}, "real_prefix_flips": {}}
        for s in ALL_SPLIT_NAMES:
            f_agg["fixed"][s] = {
                str(k): _agg_split_metrics([eval_closed[t]["fixed"][s][str(k)] for t in tags])
                for k in ev["fixed_depths"]
            }
        if mode in ("cond_dual", "cond_gain"):
            f_agg["adaptive"] = {
                "thresholds": [eval_closed[t]["adaptive"]["threshold"] for t in tags],
                "selection_rules": [eval_closed[t]["adaptive"]["selection_rule"] for t in tags],
                "splits": {
                    s: _agg_split_metrics([eval_closed[t]["adaptive"]["splits"][s] for t in tags])
                    for s in ALL_SPLIT_NAMES
                },
            }
            for t, sd in zip(tags, actual_seeds):
                locked = eval_closed[t]["adaptive"]["threshold"]
                for g in eval_closed[t]["adaptive"]["dev_grid"]:
                    dev_grid_rows.append({"family": fam, "seed": sd, "threshold": g["threshold"], "is_locked": int(abs(g["threshold"] - locked) < 1e-9), "dev_f1": g["dev_f1"], "dev_premature": g["dev_premature"], "dev_avg_passages": g["dev_avg_passages"]})
                for sp, sw in eval_closed[t]["adaptive"]["sweeps"].items():
                    for row in sw:
                        sweep_rows.append({"family": fam, "seed": sd, "split": sp, "threshold": row["threshold"], "para_f1": row.get("para_f1"), "fcr": row.get("full_chain_recall"), "avg_passages": row.get("avg_passages"), "premature_stop": row.get("premature_stop_rate"), "rejection_rate": row.get("rejection_rate")})

        if mode == "cond_dual":
            stop_attr_export[fam] = {t: eval_closed[t]["stopping_attribution"] for t in tags}
            cal_abl_export[fam] = {
                t: {
                    "calibration": eval_closed[t]["calibration"],
                    "cross_domain_cal": eval_closed[t]["cross_domain_cal"],
                    "gain_stop_params": {"threshold": eval_closed[t]["same_traj_policies"]["gain_stop"]["threshold"], "rule": eval_closed[t]["same_traj_policies"]["gain_stop"]["rule"]},
                    "joint_conflict_params": {"tau_suff": eval_closed[t]["same_traj_policies"]["joint_conflict_stop"]["tau_suff"], "gamma_gain": eval_closed[t]["same_traj_policies"]["joint_conflict_stop"]["gamma_gain"], "rule": eval_closed[t]["same_traj_policies"]["joint_conflict_stop"]["rule"]},
                    "meta_stopper_model": eval_closed[t]["same_traj_policies"]["meta_stopper"]["model"],
                    "ablations": eval_closed[t]["ablations"],
                }
                for t in tags
            }
            for s in ("eval_hotpot", "eval_musique_ans", "eval_twowiki", "eval_twowiki_confirm"):
                f_agg["paired_sufficiency"][s] = {m: _mean_std([eval_closed[t]["paired_sufficiency"][s][m] for t in tags]) for m in ("auroc", "pair_rank_acc", "paired_both_correct_at_tau", "suff_f1_at_tau", "order_perm_flip_rate_at_05", "order_perm_flip_rate_at_05_untrunc", "order_perm_flip_rate_at_tau", "order_perm_flip_rate_at_tau_untrunc")}
            for sp in ("eval_musique_ans", "eval_twowiki", "eval_twowiki_confirm"):
                f_agg["real_prefix_flips"][sp] = {m: _mean_std([eval_closed[t]["real_prefix_flips"][sp][m] for t in tags]) for m in ("flip_at_05", "flip_at_tau", "flip_at_tau_untrunc")}
            for pol in ("gain_stop", "joint_conflict_stop", "meta_stopper"):
                f_agg["same_traj_policies"][pol] = {
                    s: _agg_split_metrics([eval_closed[t]["same_traj_policies"][pol]["splits"][s] for t in tags])
                    for s in EVAL_SPLITS + ("eval_musique_unans",)
                }
        agg["families"][fam] = f_agg

    _write_json(exp / "closed_pool_agg.json", agg)
    _write_json(exp / "stopping_attribution.json", stop_attr_export)
    _write_json(exp / "calibration_and_ablations.json", cal_abl_export)

    if dev_grid_rows:
        with (exp / "dev_calibration_grid.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(dev_grid_rows[0].keys()))
            w.writeheader()
            w.writerows(dev_grid_rows)
    if sweep_rows:
        with (exp / "threshold_sweeps.csv").open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(sweep_rows[0].keys()))
            w.writeheader()
            w.writerows(sweep_rows)

    # Multi-seed paired bootstrap with strict seed intersection (fixes M9).
    boot = {}

    def _per_q_f1(tag, sp, policy, thr=None, fk=2, gthr=None, meta=None):
        recs = _read_jsonl(out / f"splits/{sp}.jsonl")
        trajs = json.loads((out / "trajs" / tag / f"{sp}.json").read_text(encoding="utf-8"))
        vals = [paragraph_set_f1(replay_trajectory(t, policy, threshold=thr or 0.5, fixed_k=fk, max_passages=tr["max_passages"], gain_threshold=gthr, meta_model=meta)["selected"], r["gold"]) for r, t in zip(recs, trajs)]
        return vals, [str(r["cluster_id"]) for r in recs]

    for sp in EVAL_SPLITS:
        boot[sp] = {}
        seeds_cd = {s for s in tr["seeds"] if f"cond_dual_s{s}" in eval_closed}
        seeds_fi = {s for s in tr["seeds"] if f"ft_indep_s{s}" in eval_closed}
        seeds_go = {s for s in tr["seeds"] if f"cond_gain_only_s{s}" in eval_closed}
        seeds_ep = {s for s in tr["seeds"] if f"cond_dual_errpref_perm_s{s}" in eval_closed}

        common_di = sorted(seeds_cd & seeds_fi)
        if common_di:
            va, vb, cids = [], [], None
            for s in common_di:
                x, cids = _per_q_f1(f"cond_dual_s{s}", sp, "suff_stop", thr=eval_closed[f"cond_dual_s{s}"]["adaptive"]["threshold"])
                y, _ = _per_q_f1(f"ft_indep_s{s}", sp, "fixed", fk=2)
                va.append(x)
                vb.append(y)
            boot[sp]["cond_dual_adp_vs_ft_indep_k2"] = multi_seed_paired_bootstrap(va, vb, cids, ev["bootstrap_resamples"], ev["bootstrap_seed"])

        common_dg = sorted(seeds_cd & seeds_go)
        if common_dg:
            va, vb, cids = [], [], None
            for s in common_dg:
                x, cids = _per_q_f1(f"cond_dual_s{s}", sp, "suff_stop", thr=eval_closed[f"cond_dual_s{s}"]["adaptive"]["threshold"])
                y, _ = _per_q_f1(f"cond_gain_only_s{s}", sp, "gain_stop", thr=eval_closed[f"cond_gain_only_s{s}"]["adaptive"]["threshold"])
                va.append(x)
                vb.append(y)
            boot[sp]["cond_dual_adp_vs_gain_only_adp"] = multi_seed_paired_bootstrap(va, vb, cids, ev["bootstrap_resamples"], ev["bootstrap_seed"])

        if seeds_cd:
            va, vb, cids = [], [], None
            for s in sorted(seeds_cd):
                jc = eval_closed[f"cond_dual_s{s}"]["same_traj_policies"]["joint_conflict_stop"]
                x, cids = _per_q_f1(f"cond_dual_s{s}", sp, "joint_conflict_stop", thr=jc["tau_suff"], gthr=jc["gamma_gain"])
                y, _ = _per_q_f1(f"cond_dual_s{s}", sp, "suff_stop", thr=eval_closed[f"cond_dual_s{s}"]["adaptive"]["threshold"])
                va.append(x)
                vb.append(y)
            boot[sp]["joint_conflict_vs_suff_stop"] = multi_seed_paired_bootstrap(va, vb, cids, ev["bootstrap_resamples"], ev["bootstrap_seed"])

        common_ep = sorted(seeds_cd & seeds_ep)
        if common_ep:
            va, vb, cids = [], [], None
            for s in common_ep:
                x, cids = _per_q_f1(f"cond_dual_errpref_perm_s{s}", sp, "suff_stop", thr=eval_closed[f"cond_dual_errpref_perm_s{s}"]["adaptive"]["threshold"])
                y, _ = _per_q_f1(f"cond_dual_s{s}", sp, "suff_stop", thr=eval_closed[f"cond_dual_s{s}"]["adaptive"]["threshold"])
                va.append(x)
                vb.append(y)
            boot[sp]["errpref_perm_vs_cond_dual"] = multi_seed_paired_bootstrap(va, vb, cids, ev["bootstrap_resamples"], ev["bootstrap_seed"])
    _write_json(exp / "bootstrap_cis.json", boot)

    cur_src_sum = _source_digests(cfg_path)
    sp_sha_sum = _splits_sha(out)
    ec_sha_sum = _sha256_file(out / "eval_closed_summary.json")
    rec_sha_sum = _sha256_file(out / "recovery_summary.json") if (out / "recovery_summary.json").is_file() else None
    for fname in ("overfit.json", "recovery_summary.json", "recovery_funnel_full.json", "reader_summary.json", "intervention_summary.json", "llm_selfcheck_pareto.json", "pruning_summary.json", "reader2_summary.json"):
        src = out / fname
        if not src.is_file():
            continue
        if fname == "overfit.json":
            (exp / fname).write_bytes(src.read_bytes())
            continue
        if fname == "reader2_summary.json":
            r2_obj = json.loads(src.read_text(encoding="utf-8"))
            if r2_obj.get("status") != "completed":
                (exp / fname).write_bytes(src.read_bytes())
                continue
        mp = out / (
            "reader_summary.meta.json"
            if fname in ("recovery_funnel_full.json", "intervention_summary.json")
            else f"{Path(fname).stem}.meta.json"
        )
        expected_sum = {"source_sha256": cur_src_sum, "splits_summary_sha256": sp_sha_sum, "eval_closed_sha256": ec_sha_sum}
        if fname in ("reader_summary.json", "recovery_funnel_full.json", "intervention_summary.json"):
            expected_sum["recovery_sha256"] = rec_sha_sum
        _verify_cache_meta(mp, expected_sum, fname)
        (exp / fname).write_bytes(src.read_bytes())
    if (out / "splits/summary.json").is_file():
        (exp / "splits_summary.json").write_bytes((out / "splits/summary.json").read_bytes())

    tms = {}
    for fam, _, _ in ALL_FAMILIES:
        for s in tr["seeds"]:
            mp = out / "models" / f"{fam}_s{s}" / "train_manifest.json"
            if mp.is_file():
                tms[f"{fam}_s{s}"] = json.loads(mp.read_text(encoding="utf-8"))
    _write_json(exp / "train_manifests.json", tms)
    env_freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], stdout=subprocess.PIPE, text=True).stdout
    _write_json(exp / "environment.json", {"packages": [ln.strip() for ln in env_freeze.splitlines() if ln.strip()]})
    _write_json(exp / "run_manifest.json", {
        "run_id": out.name,
        "git_sha": os.environ.get("EXP_GIT_SHA", "unknown"),
        "source_sha256": _source_digests(cfg_path),
        "splits_summary_sha256": _splits_sha(out),
        "config": cfg,
        "exported_files": sorted(p.name for p in exp.iterdir() if p.is_file()),
    })

    # Unified < 2 MiB size enforcement on EVERY exported file (fixes M9).
    oversized = []
    for p in sorted(exp.iterdir()):
        if p.is_file() and p.stat().st_size > MAX_EXPORT_BYTES:
            oversized.append(f"{p.name}: {p.stat().st_size} bytes")
    if oversized:
        raise RuntimeError(f"Export files exceed 2 MiB limit: {', '.join(oversized)}")
    print(f"SUMMARIZE COMPLETE: {len(list(exp.iterdir()))} files in {exp} (all <= 2 MiB)", flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=[
        "prepare", "overfit", "oof_prefixes", "train", "eval_closed",
        "eval_recovery", "eval_pruning", "eval_reader", "eval_llm_selfcheck",
        "eval_reader2", "summarize", "all",
    ])
    p.add_argument("--config", default=str(ROOT / "configs/exp_v3.toml"))
    p.add_argument("--run-dir", required=True, type=Path)
    p.add_argument("--family", default="cond_dual")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--force", action="store_true", help="Force re-run of evaluation stages only (preserves trained models/OOF).")
    p.add_argument("--force-retrain", action="store_true", help="Also force re-run of OOF and training stages.")
    args = p.parse_args()

    out = _guard_remote(args.run_dir)
    cfg = _load_cfg(args.config)
    cfg_path = args.config
    eval_force = bool(args.force or args.force_retrain)
    if args.cmd == "prepare":
        cmd_prepare(cfg, out, cfg_path=cfg_path)
    elif args.cmd == "overfit":
        cmd_overfit(cfg, out, cfg_path=cfg_path)
    elif args.cmd == "oof_prefixes":
        cmd_oof_prefixes(cfg, out, args.seed, force=args.force_retrain, cfg_path=cfg_path)
    elif args.cmd == "train":
        cmd_train(cfg, out, args.family, args.seed, force=args.force_retrain, cfg_path=cfg_path)
    elif args.cmd == "eval_closed":
        cmd_eval_closed(cfg, out, force=eval_force, cfg_path=cfg_path)
    elif args.cmd == "eval_recovery":
        cmd_eval_recovery(cfg, out, force=eval_force, cfg_path=cfg_path)
    elif args.cmd == "eval_pruning":
        cmd_eval_pruning(cfg, out, force=eval_force, cfg_path=cfg_path)
    elif args.cmd == "eval_reader":
        cmd_eval_reader(cfg, out, force=eval_force, cfg_path=cfg_path)
    elif args.cmd == "eval_llm_selfcheck":
        cmd_eval_llm_selfcheck(cfg, out, force=eval_force, cfg_path=cfg_path)
    elif args.cmd == "eval_reader2":
        cmd_eval_reader2(cfg, out, force=eval_force, cfg_path=cfg_path)
    elif args.cmd == "summarize":
        cmd_summarize(cfg, out, cfg_path=cfg_path)
    elif args.cmd == "all":
        cmd_prepare(cfg, out, cfg_path=cfg_path)
        cmd_overfit(cfg, out, cfg_path=cfg_path)
        for s in cfg["training"]["seeds"]:
            cmd_oof_prefixes(cfg, out, s, force=args.force_retrain, cfg_path=cfg_path)
        for fam, _, _ in ALL_FAMILIES:
            for s in cfg["training"]["seeds"]:
                cmd_train(cfg, out, fam, s, force=args.force_retrain, cfg_path=cfg_path)
        cmd_eval_closed(cfg, out, force=eval_force, cfg_path=cfg_path)
        cmd_eval_recovery(cfg, out, force=eval_force, cfg_path=cfg_path)
        cmd_eval_pruning(cfg, out, force=eval_force, cfg_path=cfg_path)
        cmd_eval_reader(cfg, out, force=eval_force, cfg_path=cfg_path)
        cmd_eval_llm_selfcheck(cfg, out, force=eval_force, cfg_path=cfg_path)
        try:
            cmd_eval_reader2(cfg, out, force=eval_force, cfg_path=cfg_path)
        except Exception as exc:
            print(f"READER2 FAILED (continuing to summarize): {exc}", flush=True)
            _write_json(out / "reader2_summary.json", {"status": "failed", "error": repr(exc)})
        cmd_summarize(cfg, out, cfg_path=cfg_path)


if __name__ == "__main__":
    main()
