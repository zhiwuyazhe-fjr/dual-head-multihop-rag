"""Cross-encoder loading, candidate-protected packing, and trajectory-logged selection."""
import random
import time
from src.evidence import Item, encode


def pack_input(question, selected_docs, candidate_doc, tokenizer, max_length=1024):
    """Pack (question, selected, candidate) protecting candidate tokens."""
    item = Item(question=question, selected=selected_docs, candidate=candidate_doc, gain=0, sufficient=0)
    return encode(item, tokenizer, max_length)


def format_selected(docs, indices):
    """Join selected paragraphs in explicit order with clear separator."""
    if not indices:
        return ""
    return "\n\n".join(f"[{k+1}] {docs[i]}" for k, i in enumerate(indices))


def load_selector(
    model_path_or_id,
    revision=None,
    mode="dual",
    is_raw_modernbert=False,
    local_only=False,
    is_trained_checkpoint=False,
):
    """Load GTE-reranker, raw ModernBERT, or a saved fine-tuned checkpoint with strict verification.

    Modes:
      - 'dual': 2 outputs [gain, sufficiency]
      - 'gain_only': 1 output [gain]
      - 'indep': 1 output [gain] (trained on empty prefix)
      - 'frozen': 1 output [relevance] from GTE
    """
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    from pathlib import Path
    kwargs = dict(trust_remote_code=False)
    is_local_dir = Path(str(model_path_or_id)).is_dir()
    if revision and not is_local_dir:
        kwargs["revision"] = revision
    if local_only:
        kwargs["local_files_only"] = True

    tok = AutoTokenizer.from_pretrained(model_path_or_id, **kwargs)
    num_out = 2 if mode == "dual" else 1

    if is_trained_checkpoint:
        model, info = AutoModelForSequenceClassification.from_pretrained(
            model_path_or_id,
            use_safetensors=True,
            attn_implementation="sdpa",
            output_loading_info=True,
            **kwargs,
        )
        bad = {k: info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(k)}
        if bad:
            raise RuntimeError(f"Trained checkpoint loading issues: {bad}")
        if int(model.classifier.out_features) != num_out:
            raise ValueError(f"Expected {num_out}-output head for mode={mode}, got {model.classifier.out_features}")
        model.num_labels = model.config.num_labels = num_out
    elif not is_raw_modernbert:
        model, info = AutoModelForSequenceClassification.from_pretrained(
            model_path_or_id,
            use_safetensors=True,
            attn_implementation="sdpa",
            output_loading_info=True,
            **kwargs,
        )
        bad = {k: info.get(k) for k in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs") if info.get(k)}
        if bad:
            raise RuntimeError(f"GTE loading issues: {bad}")
        head = model.classifier
        if head.out_features != 1:
            raise ValueError(f"Expected 1-output GTE head, got {head.out_features}")
        if getattr(model.config, "classifier_pooling", None) != "mean":
            raise ValueError(f"Expected mean pooling, got {getattr(model.config, 'classifier_pooling', None)}")
        if num_out == 2:
            new_head = torch.nn.Linear(head.in_features, 2, bias=head.bias is not None)
            with torch.no_grad():
                new_head.weight[0].copy_(head.weight[0])
                if head.bias is not None:
                    new_head.bias[0].copy_(head.bias[0])
                # Fresh orthogonal/small initialization for sufficiency head (row 1).
                torch.nn.init.normal_(new_head.weight[1], mean=0.0, std=0.02)
                if new_head.bias is not None:
                    new_head.bias[1].zero_()
            model.classifier = new_head
            model.num_labels = model.config.num_labels = 2
    else:
        model, info = AutoModelForSequenceClassification.from_pretrained(
            model_path_or_id,
            num_labels=num_out,
            use_safetensors=True,
            attn_implementation="sdpa",
            output_loading_info=True,
            **kwargs,
        )
        if info.get("mismatched_keys") or info.get("error_msgs"):
            raise RuntimeError(f"ModernBERT loading errors: {info}")
        unexpected = set(info.get("unexpected_keys") or [])
        bad_unexpected = unexpected - {"decoder.bias"}
        if bad_unexpected:
            raise RuntimeError(f"Unexpected non-MLM keys in ModernBERT: {sorted(bad_unexpected)}")
        # Only classifier / classification head parameters may be newly initialized.
        missing = info.get("missing_keys") or []
        bad_missing = [k for k in missing if not (k.startswith("classifier.") or k.startswith("head."))]
        if bad_missing:
            raise RuntimeError(f"Unexpected missing encoder keys in ModernBERT: {bad_missing}")
        if getattr(model.config, "classifier_pooling", None) != "mean":
            raise ValueError(f"Expected mean pooling on ModernBERT to match GTE, got {getattr(model.config, 'classifier_pooling', None)}")
        model.num_labels = model.config.num_labels = num_out

    return model, tok


def pack_pretokenized(q_ids, s_ids, d_ids, cls_id, sep_id, max_length=1024):
    """Bit-for-bit identical packing to src.evidence.encode on pre-tokenized ID lists."""
    room = max_length - len(q_ids) - 4
    if room < 64 or not d_ids:
        raise ValueError("Question too long or empty candidate")
    kept_d = d_ids[:room] if not s_ids else d_ids[:max(room // 2, room - len(s_ids))]
    kept_s = s_ids[:room - len(kept_d)]
    ids = [cls_id, *q_ids, sep_id, *kept_s, sep_id, *kept_d, sep_id]
    return ids, (len(s_ids) - len(kept_s), len(d_ids) - len(kept_d))


def score_packed(model, pad_id, encoded_ids, batch_size=128, device="cuda"):
    """Score pre-encoded input_id lists with length sorting and dynamic padding."""
    import numpy as np
    import torch

    n_out = int(model.classifier.out_features)
    if not encoded_ids:
        return np.zeros((0, n_out), dtype=np.float32)

    order = sorted(range(len(encoded_ids)), key=lambda i: len(encoded_ids[i]))
    out = np.zeros((len(encoded_ids), n_out), dtype=np.float32)
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            seqs = [encoded_ids[i] for i in idxs]
            max_l = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
            for row_i, seq in enumerate(seqs):
                input_ids[row_i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[row_i, :len(seq)] = 1
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite logits during scoring")
            probs = logits.float().sigmoid().cpu().numpy()
            for row_i, orig_i in enumerate(idxs):
                out[orig_i] = probs[row_i]
    return out


def run_closed_pool_batch(
    records,
    model,
    tokenizer,
    mode,
    max_passages=5,
    max_length=1024,
    batch_size=128,
    ablation="none",
    seed=42,
):
    """Cross-question batched greedy trajectory scoring (mathematically identical to single-record).

    Pre-tokenizes questions and candidate documents once per record, and prefix texts once per
    record per step, then scores all active candidate pairs across questions in one sorted batch.
    """
    import torch

    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    # Pre-tokenize q and each doc once per record.
    pre_q = [tokenizer.encode(r["q"], add_special_tokens=False) for r in records]
    pre_docs = [[tokenizer.encode(d, add_special_tokens=False) for d in r["docs"]] for r in records]
    n_recs = len(records)

    if mode == "indep":
        torch.cuda.synchronize()
        t0 = time.monotonic()
        enc_all = []
        offsets = []
        tp_c_list = [0] * n_recs
        tc_c_list = [0] * n_recs
        tp_t_list = [0] * n_recs
        tc_t_list = [0] * n_recs
        for ri in range(n_recs):
            start = len(enc_all)
            qi = pre_q[ri]
            for di in pre_docs[ri]:
                ids, (dp, dc) = pack_pretokenized(qi, [], di, cls_id, sep_id, max_length)
                enc_all.append(ids)
                if dp > 0:
                    tp_c_list[ri] += 1
                    tp_t_list[ri] += dp
                if dc > 0:
                    tc_c_list[ri] += 1
                    tc_t_list[ri] += dc
            offsets.append((start, len(enc_all)))
        probs = score_packed(model, pad_id, enc_all, batch_size=batch_size)
        torch.cuda.synchronize()
        total_ms = (time.monotonic() - t0) * 1000.0
        amort_ms = total_ms / max(1, len(enc_all))
        trajs = []
        for ri, r in enumerate(records):
            st, en = offsets[ri]
            n_docs = en - st
            k_max = min(max_passages, n_docs)
            scores = probs[st:en, 0].tolist()
            ranked = sorted(range(n_docs), key=lambda i: (-scores[i], i))
            rec_ms = amort_ms * n_docs
            steps = [
                {
                    "step": rank_i + 1,
                    "chosen": int(ranked[rank_i]),
                    "gain": float(scores[ranked[rank_i]]),
                    "suff": None,
                    "calls": n_docs if rank_i == 0 else 0,
                    "step_ms": rec_ms if rank_i == 0 else 0.0,
                    "trunc_prefix": tp_c_list[ri] if rank_i == 0 else 0,
                    "trunc_cand": tc_c_list[ri] if rank_i == 0 else 0,
                }
                for rank_i in range(k_max)
            ]
            trajs.append({
                "id": str(r["id"]),
                "steps": steps,
                "full_ranking": [int(i) for i in ranked],
                "total_calls": n_docs,
                "total_ms": rec_ms,
                "trunc_prefix": tp_c_list[ri],
                "trunc_cand": tc_c_list[ri],
                "trunc_prefix_toks": tp_t_list[ri],
                "trunc_cand_toks": tc_t_list[ri],
            })
        return trajs

    # Iterative conditional selection across all active records simultaneously.
    selected_all = [[] for _ in range(n_recs)]
    remaining_all = [list(range(len(r["docs"]))) for r in records]
    steps_all = [[] for _ in range(n_recs)]
    total_calls = [0] * n_recs
    total_ms = [0.0] * n_recs
    tp_c_all = [0] * n_recs
    tc_c_all = [0] * n_recs
    tp_t_all = [0] * n_recs
    tc_t_all = [0] * n_recs
    rngs = [random.Random(f"{r['id']}-{seed}-{ablation}") for r in records]

    for step_i in range(max_passages):
        active = [ri for ri in range(n_recs) if len(selected_all[ri]) < min(max_passages, len(records[ri]["docs"])) and remaining_all[ri]]
        if not active:
            break
        enc_all = []
        slices = []  # (ri, start, end, step_tp_c, step_tc_c)
        for ri in active:
            r = records[ri]
            sel = selected_all[ri]
            rem = remaining_all[ri]
            qi = pre_q[ri]
            start = len(enc_all)
            stp_c = stc_c = 0
            if ablation == "rand_prefix" and sel:
                # Construct random prefix PER CANDIDATE excluding both selected docs and ci itself,
                # so duplicate-candidate suppression is never accidentally triggered.
                for ci in rem:
                    pool_other = [i for i in range(len(r["docs"])) if i not in sel and i != ci]
                    k_pick = min(len(sel), len(pool_other))
                    fake = random.Random(f"{r['id']}-{step_i}-{ci}-{seed}-{ablation}").sample(pool_other, k_pick) if k_pick > 0 else []
                    p_text = format_selected(r["docs"], fake)
                    s_ids = tokenizer.encode(p_text, add_special_tokens=False) if p_text else []
                    ids, (dp, dc) = pack_pretokenized(qi, s_ids, pre_docs[ri][ci], cls_id, sep_id, max_length)
                    enc_all.append(ids)
                    if dp > 0:
                        stp_c += 1
                        tp_t_all[ri] += dp
                    if dc > 0:
                        stc_c += 1
                        tc_t_all[ri] += dc
            else:
                prefix_text = "" if ablation == "no_prefix" else format_selected(r["docs"], sel)
                s_ids = tokenizer.encode(prefix_text, add_special_tokens=False) if prefix_text else []
                for ci in rem:
                    ids, (dp, dc) = pack_pretokenized(qi, s_ids, pre_docs[ri][ci], cls_id, sep_id, max_length)
                    enc_all.append(ids)
                    if dp > 0:
                        stp_c += 1
                        tp_t_all[ri] += dp
                    if dc > 0:
                        stc_c += 1
                        tc_t_all[ri] += dc
            slices.append((ri, start, len(enc_all), stp_c, stc_c))

        torch.cuda.synchronize()
        ts = time.monotonic()
        probs = score_packed(model, pad_id, enc_all, batch_size=batch_size)
        torch.cuda.synchronize()
        step_wall_ms = (time.monotonic() - ts) * 1000.0
        amort_ms = step_wall_ms / max(1, len(enc_all))

        for ri, start, end, stp_c, stc_c in slices:
            rem = remaining_all[ri]
            n_rem = end - start
            gains = probs[start:end, 0].tolist()
            best_pos = max(range(n_rem), key=lambda j: (gains[j], -rem[j]))
            chosen = rem[best_pos]
            best_gain = float(gains[best_pos])
            second_gain = float(sorted(gains, reverse=True)[1]) if len(gains) >= 2 else 0.0
            best_suff = float(probs[start + best_pos, 1]) if probs.shape[1] > 1 else None
            max_suff = float(probs[start:end, 1].max()) if probs.shape[1] > 1 else None
            rec_ms = amort_ms * n_rem

            total_calls[ri] += n_rem
            total_ms[ri] += rec_ms
            tp_c_all[ri] += stp_c
            tc_c_all[ri] += stc_c
            steps_all[ri].append({
                "step": step_i + 1,
                "chosen": int(chosen),
                "gain": best_gain,
                "second_gain": second_gain,
                "suff": best_suff,
                "max_suff": max_suff,
                "calls": n_rem,
                "step_ms": rec_ms,
                "trunc_prefix": stp_c,
                "trunc_cand": stc_c,
            })
            selected_all[ri].append(chosen)
            rem.remove(chosen)

    return [
        {
            "id": str(records[ri]["id"]),
            "steps": steps_all[ri],
            "total_calls": total_calls[ri],
            "total_ms": total_ms[ri],
            "trunc_prefix": tp_c_all[ri],
            "trunc_cand": tc_c_all[ri],
            "trunc_prefix_toks": tp_t_all[ri],
            "trunc_cand_toks": tc_t_all[ri],
        }
        for ri in range(n_recs)
    ]


def score_pairs(model, tokenizer, pairs_qsd, max_length=1024, batch_size=32, device="cuda"):
    """Score list of (question, selected_text, candidate_text) triples.

    Returns (probs_np [N, C], trunc_prefix_cnt, trunc_cand_cnt, trunc_prefix_toks, trunc_cand_toks).
    """
    import numpy as np
    import torch

    if not pairs_qsd:
        return np.zeros((0, model.num_labels), dtype=np.float32), 0, 0, 0, 0

    encoded = []
    tp_cnt = tc_cnt = tp_tok = tc_tok = 0
    for q, s, d in pairs_qsd:
        ids, (dp, dc) = pack_input(q, s, d, tokenizer, max_length)
        encoded.append(ids)
        if dp > 0:
            tp_cnt += 1
            tp_tok += dp
        if dc > 0:
            tc_cnt += 1
            tc_tok += dc

    # Sort by length to minimize padding waste during inference.
    order = sorted(range(len(encoded)), key=lambda i: len(encoded[i]))
    n_out = int(model.classifier.out_features)
    out = np.zeros((len(encoded), n_out), dtype=np.float32)

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(order), batch_size):
            idxs = order[start:start + batch_size]
            seqs = [encoded[i] for i in idxs]
            max_l = max(len(s) for s in seqs)
            input_ids = torch.full((len(seqs), max_l), pad_id, dtype=torch.long)
            attn_mask = torch.zeros((len(seqs), max_l), dtype=torch.long)
            for row_i, seq in enumerate(seqs):
                input_ids[row_i, :len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[row_i, :len(seq)] = 1
            input_ids = input_ids.to(device, non_blocking=True)
            attn_mask = attn_mask.to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = model(input_ids=input_ids, attention_mask=attn_mask).logits
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite logits during scoring")
            probs = logits.float().sigmoid().cpu().numpy()
            for row_i, orig_i in enumerate(idxs):
                out[orig_i] = probs[row_i]
    return out, tp_cnt, tc_cnt, tp_tok, tc_tok


def run_closed_pool_record(
    record,
    model,
    tokenizer,
    mode,
    max_passages=5,
    max_length=1024,
    batch_size=32,
    ablation="none",
    seed=42,
):
    """Run full greedy selection trajectory up to min(max_passages, len(docs)).

    Supports mode in {'indep', 'cond_gain', 'cond_dual'}.
    Supports ablation in {'none', 'no_prefix', 'rand_prefix'}.
    Always records the full step-by-step trajectory so any threshold or depth k
    can be evaluated cleanly offline without extra forward passes.
    """
    import torch

    docs = record["docs"]
    q = record["q"]
    n_docs = len(docs)
    k_max = min(max_passages, n_docs)

    torch.cuda.synchronize()
    t_total_start = time.monotonic()

    if mode == "indep":
        triples = [(q, "", d) for d in docs]
        probs, tp_c, tc_c, tp_t, tc_t = score_pairs(model, tokenizer, triples, max_length, batch_size)
        torch.cuda.synchronize()
        elapsed_ms = (time.monotonic() - t_total_start) * 1000.0
        scores = probs[:, 0].tolist()
        ranked = sorted(range(n_docs), key=lambda i: (-scores[i], i))
        steps = []
        for rank_i in range(k_max):
            idx = ranked[rank_i]
            steps.append({
                "step": rank_i + 1,
                "chosen": int(idx),
                "gain": float(scores[idx]),
                "suff": None,
                "calls": n_docs if rank_i == 0 else 0,
                "step_ms": elapsed_ms if rank_i == 0 else 0.0,
                "trunc_prefix": tp_c if rank_i == 0 else 0,
                "trunc_cand": tc_c if rank_i == 0 else 0,
            })
        return {
            "id": str(record["id"]),
            "steps": steps,
            "full_ranking": [int(i) for i in ranked],
            "total_calls": n_docs,
            "total_ms": elapsed_ms,
            "trunc_prefix": tp_c,
            "trunc_cand": tc_c,
            "trunc_prefix_toks": tp_t,
            "trunc_cand_toks": tc_t,
        }

    # Iterative conditional selection (cond_gain or cond_dual).
    rng = random.Random(f"{record['id']}-{seed}-{ablation}")
    selected = []
    remaining = list(range(n_docs))
    steps = []
    total_calls = 0
    total_tp_c = total_tc_c = total_tp_t = total_tc_t = 0

    for step_i in range(k_max):
        if not remaining:
            break
        if ablation == "rand_prefix" and selected:
            triples = []
            for ci in remaining:
                pool_other = [i for i in range(n_docs) if i not in selected and i != ci]
                k_pick = min(len(selected), len(pool_other))
                fake = random.Random(f"{record['id']}-{step_i}-{ci}-{seed}-{ablation}").sample(pool_other, k_pick) if k_pick > 0 else []
                triples.append((q, format_selected(docs, fake), docs[ci]))
        else:
            prefix_text = "" if ablation == "no_prefix" else format_selected(docs, selected)
            triples = [(q, prefix_text, docs[i]) for i in remaining]
        torch.cuda.synchronize()
        ts = time.monotonic()
        probs, tp_c, tc_c, tp_t, tc_t = score_pairs(model, tokenizer, triples, max_length, batch_size)
        torch.cuda.synchronize()
        step_ms = (time.monotonic() - ts) * 1000.0

        total_calls += len(remaining)
        total_tp_c += tp_c
        total_tc_c += tc_c
        total_tp_t += tp_t
        total_tc_t += tc_t

        gains = probs[:, 0].tolist()
        best_pos = max(range(len(remaining)), key=lambda j: (gains[j], -remaining[j]))
        chosen = remaining[best_pos]
        best_gain = float(gains[best_pos])
        second_gain = float(sorted(gains, reverse=True)[1]) if len(gains) >= 2 else 0.0
        best_suff = float(probs[best_pos, 1]) if probs.shape[1] > 1 else None
        max_suff = float(probs[:, 1].max()) if probs.shape[1] > 1 else None

        steps.append({
            "step": step_i + 1,
            "chosen": int(chosen),
            "gain": best_gain,
            "second_gain": second_gain,
            "suff": best_suff,
            "max_suff": max_suff,
            "calls": len(remaining),
            "step_ms": step_ms,
            "trunc_prefix": tp_c,
            "trunc_cand": tc_c,
        })
        selected.append(chosen)
        remaining.remove(chosen)

    torch.cuda.synchronize()
    total_ms = (time.monotonic() - t_total_start) * 1000.0
    return {
        "id": str(record["id"]),
        "steps": steps,
        "total_calls": total_calls,
        "total_ms": total_ms,
        "trunc_prefix": total_tp_c,
        "trunc_cand": total_tc_c,
        "trunc_prefix_toks": total_tp_t,
        "trunc_cand_toks": total_tc_t,
    }


def replay_trajectory(
    traj,
    policy,
    threshold=0.5,
    fixed_k=2,
    max_passages=5,
    gain_threshold=None,
    meta_model=None,
):
    """Replay a saved greedy trajectory under a stopping policy.

    Policies:
      - 'fixed': select first fixed_k passages
      - 'suff_stop': stop affirmatively after step t when suff_t >= threshold
      - 'gain_stop': stop affirmatively before adding step t>=2 when gain_t < threshold
      - 'joint_conflict_stop': stop affirmatively after step t when suff_t >= threshold AND
        next-step max gain < gain_threshold (honestly charging the peek step's calls/ms with
        no double-counting when overriding a conflict)
      - 'meta_stopper': dev-fitted logistic stopping classifier using observable step features
        and honest next-step peek accounting
    Returns dict with selected indices, stopped_affirmatively, budget_exhausted, calls, ms.
    """
    steps = traj["steps"][:max_passages]
    selected = []
    calls = 0
    ms = 0.0
    stopped_aff = False
    budget_exh = False
    conflict_overrides = 0

    if policy == "fixed":
        take = min(fixed_k, len(steps))
        for st in steps[:take]:
            selected.append(st["chosen"])
            calls += st["calls"]
            ms += st["step_ms"]
        budget_exh = (take >= max_passages and take == len(steps))
    elif policy == "suff_stop":
        for i, st in enumerate(steps):
            selected.append(st["chosen"])
            calls += st["calls"]
            ms += st["step_ms"]
            if st["suff"] is not None and st["suff"] >= threshold:
                stopped_aff = True
                break
        if not stopped_aff:
            budget_exh = True
    elif policy == "gain_stop":
        for i, st in enumerate(steps):
            if i == 0:
                selected.append(st["chosen"])
                calls += st["calls"]
                ms += st["step_ms"]
                continue
            calls += st["calls"]
            ms += st["step_ms"]
            if st["gain"] < threshold:
                stopped_aff = True
                break
            selected.append(st["chosen"])
        if not stopped_aff:
            budget_exh = True
    elif policy == "joint_conflict_stop":
        g_thr = 0.5 if gain_threshold is None else float(gain_threshold)
        scored_upto = -1
        for i, st in enumerate(steps):
            selected.append(st["chosen"])
            if i > scored_upto:
                calls += st["calls"]
                ms += st["step_ms"]
                scored_upto = i
            if st["suff"] is not None and st["suff"] >= threshold:
                if i + 1 >= len(steps):
                    stopped_aff = True
                    break
                nxt = steps[i + 1]
                if i + 1 > scored_upto:
                    calls += nxt["calls"]
                    ms += nxt["step_ms"]
                    scored_upto = i + 1
                if nxt["gain"] < g_thr:
                    stopped_aff = True
                    break
                conflict_overrides += 1
        if not stopped_aff:
            budget_exh = True
    elif policy == "meta_stopper":
        if meta_model is None:
            raise ValueError("meta_stopper policy requires meta_model")
        from src.exp_v3_core import predict_meta_stop
        meta_thr = float(meta_model["threshold"])
        scored_upto = -1
        for i, st in enumerate(steps):
            selected.append(st["chosen"])
            if i > scored_upto:
                calls += st["calls"]
                ms += st["step_ms"]
                scored_upto = i
            if i + 1 < len(steps) and i + 1 > scored_upto:
                calls += steps[i + 1]["calls"]
                ms += steps[i + 1]["step_ms"]
                scored_upto = i + 1
            if predict_meta_stop(meta_model, steps, i, max_passages=max_passages) >= meta_thr:
                stopped_aff = True
                break
        if not stopped_aff:
            budget_exh = True
    else:
        raise ValueError(f"Unknown policy: {policy}")

    out = {
        "selected": selected,
        "stopped_affirmatively": bool(stopped_aff),
        "budget_exhausted": bool(budget_exh),
        "calls": int(calls),
        "ms": float(ms),
    }
    if policy == "joint_conflict_stop":
        out["conflict_overrides"] = int(conflict_overrides)
    return out
