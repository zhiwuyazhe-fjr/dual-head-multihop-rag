"""Grouped benchmark sampling and supervision for the remote experiment."""
from collections import Counter, defaultdict
import json
import random
import re

from src.evidence import columns


def norm(q):
    return " ".join(re.findall(r"\w+", str(q).casefold()))


def parse(row, allow_unanswerable=False):
    """Parse HotpotQA, MuSiQue, or 2WikiMultiHopQA rows into a unified schema.

    Never places reference answers, support labels, or decompositions inside docs or q.
    """
    is_answerable = bool(row.get("answerable", True))
    if not is_answerable and not allow_unanswerable:
        return None

    if "paragraphs" in row:
        raw_titles = [str(p["title"]) for p in row["paragraphs"]]
        docs = [p["title"] + ". " + p["paragraph_text"] for p in row["paragraphs"]]
        gold = [i for i, p in enumerate(row["paragraphs"]) if p["is_supporting"]]
        aliases = list(row.get("answer_aliases", []) or [])
        decomp = row.get("question_decomposition") or []
        hops = len(decomp) if decomp else max(len(gold), 2)
        kind = f"{hops}hop"
        key = row.get("id", row.get("_id"))
    else:
        # HotpotQA struct-of-arrays or 2Wiki nested pairs (possibly JSON-encoded strings).
        def unpack(value, name):
            if isinstance(value, str):
                value = json.loads(value)
            if isinstance(value, list) and value and isinstance(value[0], (list, tuple)):
                return list(zip(*value))
            data = columns(value)
            return [data["title"], data[name]]

        titles, sents = unpack(row["context"], "sentences")
        sf_titles = set(unpack(row["supporting_facts"], "sent_id")[0])
        if len(set(titles)) != len(titles) or not sf_titles.issubset(titles):
            return None
        raw_titles = [str(t) for t in titles]
        docs = [title + ". " + " ".join(sent) for title, sent in zip(titles, sents, strict=True)]
        gold = [i for i, t in enumerate(titles) if t in sf_titles]
        aliases = []
        hops = len(gold)
        kind = row.get("type", f"{hops}hop")
        key = row.get("id", row.get("_id"))

    if is_answerable:
        if len(gold) not in (2, 3, 4) or len(docs) < len(gold) + 3:
            return None
    else:
        if len(gold) not in (0, 1, 2, 3, 4) or len(docs) < 5:
            return None

    # Destroy any ordering signal in the released corpus. Keep stable indices locally.
    order = list(range(len(docs)))
    random.Random(str(key)).shuffle(order)
    raw_answer = row.get("answer", "")
    answers = [str(raw_answer), *[str(a) for a in aliases]] if raw_answer is not None else []
    return dict(
        q=str(row["question"]),
        titles=[raw_titles[i] for i in order],
        docs=[docs[i] for i in order],
        id=str(key),
        cluster_id=str(key),
        gold=sorted(order.index(i) for i in gold),
        answers=answers,
        kind=str(kind),
        hops=int(hops),
        is_answerable=is_answerable,
    )


def rows(path, answerable=True):
    """Yield raw rows from jsonl or parquet.

    answerable=True -> only answerable; False -> only unanswerable; None -> all.
    """
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                ans_flag = bool(r.get("answerable", True))
                if answerable is not None and ans_flag != answerable:
                    continue
                yield r
    else:
        import pyarrow.parquet as pq
        for b in pq.ParquetFile(path).iter_batches(batch_size=256):
            for r in b.to_pylist():
                ans_flag = bool(r.get("answerable", True))
                if answerable is not None and ans_flag != answerable:
                    continue
                yield r


def sample(path, n, seen, exclude, seed, answerable=True):
    """Reservoir sample unique questions, with explicit exclusions."""
    rng = random.Random(seed)
    pool = []
    taken = set()
    exclude_s = {str(x) for x in exclude}
    count = 0
    for row in rows(path, answerable=answerable):
        rid = str(row.get("id", row.get("_id")))
        tag = norm(row["question"])
        if tag in seen or tag in taken or rid in exclude_s:
            continue
        r = parse(row, allow_unanswerable=(answerable is False or answerable is None))
        if r is None:
            continue
        taken.add(tag)
        count += 1
        if len(pool) < n:
            pool.append(r)
        else:
            j = rng.randrange(count)
            if j < n:
                pool[j] = r
    if len(pool) != n:
        raise ValueError((path, count, n))
    rng.shuffle(pool)
    seen.update(norm(x["q"]) for x in pool)
    return pool


def sample_stratified(
    path,
    n,
    seen,
    exclude,
    seed,
    strata_key="hops",
    min_per_stratum=None,
    answerable=True,
    update_seen=True,
):
    """Stratified sampling by hop count or question type with strict dedup/exclusions."""
    rng = random.Random(seed)
    exclude_s = {str(x) for x in exclude}
    buckets = defaultdict(list)
    taken = set()
    for row in rows(path, answerable=answerable):
        rid = str(row.get("id", row.get("_id")))
        tag = norm(row["question"])
        if tag in seen or tag in taken or rid in exclude_s:
            continue
        r = parse(row, allow_unanswerable=(answerable is False or answerable is None))
        if r is None:
            continue
        taken.add(tag)
        buckets[r[strata_key]].append(r)

    total_avail = sum(len(v) for v in buckets.values())
    if total_avail < n:
        raise ValueError(f"Not enough records in {path}: need {n}, got {total_avail}")

    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])

    # Proportional allocation with optional minimum floors.
    quotas = {}
    min_map = min_per_stratum or {}
    for k in keys:
        prop = int(round(n * len(buckets[k]) / total_avail))
        floor = min(len(buckets[k]), min_map.get(k, 0))
        quotas[k] = min(len(buckets[k]), max(prop, floor))

    # Adjust to hit exact total n.
    while sum(quotas.values()) > n:
        # Trim from largest bucket above its floor.
        candidates = [k for k in keys if quotas[k] > min(len(buckets[k]), min_map.get(k, 0))]
        if not candidates:
            candidates = [k for k in keys if quotas[k] > 0]
        pick = max(candidates, key=lambda k: quotas[k])
        quotas[pick] -= 1
    while sum(quotas.values()) < n:
        candidates = [k for k in keys if quotas[k] < len(buckets[k])]
        pick = max(candidates, key=lambda k: len(buckets[k]) - quotas[k])
        quotas[pick] += 1

    pool = []
    for k in keys:
        pool.extend(buckets[k][:quotas[k]])
    rng.shuffle(pool)
    if update_seen:
        seen.update(norm(x["q"]) for x in pool)
    return pool


def closest(pool, target, eligible):
    return min(eligible, key=lambda j: (abs(len(pool[target]) - len(pool[j])), j))


def pairs(r):
    """Matched equal-length positive/negative pair and reversed-prefix order diagnostic.

    Randomizes which prefix slot is swapped with its closest-length distractor so missing
    evidence cannot be detected from a fixed slot position.
    Returns (pos_pair, neg_pair, rev_pos_pair), where each pair is (prefix_indices, cand_index).
    """
    gold = list(r["gold"])
    rng = random.Random(str(r["id"]) + "-pair")
    rng.shuffle(gold)
    others = set(range(len(r["docs"]))) - set(gold)
    pos_prefix = gold[:-1]
    drop_pos = rng.randrange(len(pos_prefix))
    distractor = closest(r["docs"], pos_prefix[drop_pos], others)
    neg_prefix = list(pos_prefix)
    neg_prefix[drop_pos] = distractor
    rev_prefix = list(reversed(pos_prefix))
    cand = gold[-1]
    return (pos_prefix, cand), (neg_prefix, cand), (rev_prefix, cand)


def examples(r, seed):
    """Generate (prefix_indices, cand_idx, gain_label, suff_label) tuples for dual/gain training.

    Randomizes swap positions and guarantees strictly distinct indices inside every
    non-duplicate prefix, while balancing suff=1 and suff=0 at passage count H+1.
    """
    rng = random.Random(str(r["id"]) + "-" + str(seed))
    gold = list(r["gold"])
    rng.shuffle(gold)
    others = sorted(set(range(len(r["docs"])))-set(gold))
    q_toks = set(norm(r["q"]).split())
    ranked_others = sorted(
        others,
        key=lambda i: (-len(q_toks.intersection(norm(r["docs"][i]).split())), i),
    )
    hard = ranked_others[0]

    out = []
    # Gold order is randomized; targets concern support coverage, not a fixed subquestion order.
    for k in range(len(gold)):
        prev = gold[:k]
        out.append((prev, gold[k], 1, int(k == len(gold) - 1)))
        neg_cand = hard if k % 2 == 0 else rng.choice(others)
        out.append((prev, neg_cand, 0, 0))

    # Matched-distractor length-H incomplete (gain=1, suff=0), randomized slot position.
    pos_prefix = gold[:-1]
    drop_pos = rng.randrange(len(pos_prefix))
    miss = closest(r["docs"], pos_prefix[drop_pos], others)
    h_neg_prefix = list(pos_prefix)
    h_neg_prefix[drop_pos] = miss
    out.append((h_neg_prefix, gold[-1], 1, 0))

    # Duplicate-candidate state (gain=0, suff=0) — intentional duplicate of a single gold doc.
    out.append(([gold[0]], gold[0], 0, 0))

    # Length-(H+1) noisy COMPLETE positives (both gain=1 and gain=0); unique prefix indices.
    ins_pos_1 = rng.randrange(len(pos_prefix) + 1)
    h1_pos_prefix = list(pos_prefix)
    h1_pos_prefix.insert(ins_pos_1, miss)
    out.append((h1_pos_prefix, gold[-1], 1, 1))
    out.append((list(gold), hard, 0, 1))

    # Length-(H+1) noisy INCOMPLETE negatives (strictly distinct prefix indices; balance H+1).
    others_ex_miss = [x for x in others if x != miss]
    miss2 = closest(r["docs"], pos_prefix[drop_pos], others_ex_miss)
    h1_neg1_prefix = list(h_neg_prefix)
    h1_neg1_prefix.insert(rng.randrange(len(h1_neg1_prefix) + 1), miss2)
    out.append((h1_neg1_prefix, gold[-1], 1, 0))

    hard2_ex = next((x for x in ranked_others if x != miss), others_ex_miss[0])
    others_ex_pair = [x for x in others if x not in (miss, hard2_ex)]
    neg_cand_h1 = rng.choice(others_ex_pair)
    h1_neg2_prefix = list(h_neg_prefix)
    h1_neg2_prefix.insert(rng.randrange(len(h1_neg2_prefix) + 1), hard2_ex)
    out.append((h1_neg2_prefix, neg_cand_h1, 0, 0))

    return out


def indep_examples(r, seed):
    """Empty-prefix examples directly aligned to examples(r, seed) candidate multiset and hardness.

    Replaces only the single duplicate-gold negative (invalid without a prefix) with a
    second high-overlap non-supporting distractor so total count, positive candidates,
    and negative hardness match conditional training as closely as possible.
    """
    cond = examples(r, seed)
    gold_set = set(r["gold"])
    others = sorted(set(range(len(r["docs"]))) - gold_set)
    q_toks = set(norm(r["q"]).split())
    ranked_others = sorted(
        others,
        key=lambda i: (-len(q_toks.intersection(norm(r["docs"][i]).split())), i),
    )
    fallback_neg = ranked_others[1] if len(ranked_others) > 1 else ranked_others[0]

    out = []
    for pref, cand, gain, _ in cond:
        if cand in pref and cand in gold_set and gain == 0:
            # Replace intentional duplicate-gold negative with hard distractor.
            out.append(([], fallback_neg, 0, 0))
        else:
            out.append(([], cand, int(cand in gold_set), 0))
    return out


def split_summary(records):
    """Compact summary dict of hops, kinds, and doc counts."""
    return {
        "count": len(records),
        "hops": dict(sorted(Counter(r["hops"] for r in records).items())),
        "kinds": dict(sorted(Counter(r["kind"] for r in records).items())),
        "answerable": sum(1 for r in records if r["is_answerable"]),
        "unanswerable": sum(1 for r in records if not r["is_answerable"]),
        "doc_counts": dict(sorted(Counter(len(r["docs"]) for r in records).items())),
    }
