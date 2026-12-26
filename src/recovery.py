"""Pure Python/NumPy BM25 corpus index and controlled one-shot recovery setup."""
from collections import Counter
import math
import random
import re
import numpy as np


_TOKEN_RE = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN_RE.findall(str(text).casefold())


class BM25Index:
    """Lightweight Okapi BM25 over unique paragraphs in a benchmark split."""

    def __init__(self, docs, k1=1.5, b=0.75):
        self.docs = list(docs)
        self.k1 = k1
        self.b = b
        self.n_docs = len(self.docs)
        self.doc_lens = np.zeros(self.n_docs, dtype=np.float32)
        self.postings = {}  # term -> (doc_idx_array, tf_array)
        temp = {}
        for idx, doc in enumerate(self.docs):
            toks = tokenize(doc)
            self.doc_lens[idx] = len(toks)
            counts = Counter(toks)
            for term, tf in counts.items():
                if term not in temp:
                    temp[term] = ([], [])
                temp[term][0].append(idx)
                temp[term][1].append(tf)
        self.avgdl = float(np.mean(self.doc_lens)) if self.n_docs else 1.0
        self.idf = {}
        for term, (idxs, tfs) in temp.items():
            df = len(idxs)
            self.idf[term] = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self.postings[term] = (
                np.asarray(idxs, dtype=np.int32),
                np.asarray(tfs, dtype=np.float32),
            )
        self.doc_to_idx = {d: i for i, d in enumerate(self.docs)}

    def search(self, query, top_k=5, exclude_docs=None):
        """Return up to top_k (doc_text, score) pairs excluding exact strings in exclude_docs."""
        exclude = set(exclude_docs or ())
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for term in set(tokenize(query)):
            if term not in self.postings:
                continue
            idxs, tfs = self.postings[term]
            denom = tfs + self.k1 * (1.0 - self.b + self.b * self.doc_lens[idxs] / max(self.avgdl, 1e-6))
            scores[idxs] += self.idf[term] * (tfs * (self.k1 + 1.0)) / denom
        if self.n_docs == 0:
            return []
        # Mask excluded and zero-score docs only after collecting candidates.
        cand_order = np.argsort(-scores)
        results = []
        for idx in cand_order:
            doc = self.docs[int(idx)]
            if doc in exclude:
                continue
            sc = float(scores[int(idx)])
            if sc <= 0.0:
                break
            results.append((doc, sc))
            if len(results) >= top_k:
                break
        return results


def build_split_corpus_with_titles(records):
    """Collect deduplicated paragraph texts and structured title mapping across records."""
    seen = set()
    docs = []
    doc_to_title = {}
    for r in records:
        titles = r.get("titles")
        for j, d in enumerate(r["docs"]):
            if d not in seen:
                seen.add(d)
                docs.append(d)
                if titles is not None and j < len(titles):
                    doc_to_title[d] = str(titles[j])
                else:
                    doc_to_title[d] = extract_title(d)
    return BM25Index(docs), docs, doc_to_title


def build_split_corpus(records):
    """Collect deduplicated paragraph texts across records and build a BM25 index."""
    idx, docs, _ = build_split_corpus_with_titles(records)
    return idx, docs


def make_recovery_records(records, corpus_docs, seed=42, missing_frac=0.5, doc_to_title=None):
    """Create controlled recovery benchmark from answerable records with exact quota backfill.

    Half of the answerable questions have 1 unique gold paragraph removed from the initial pool
    and replaced with a distinct-title distractor from corpus_docs (pool size unchanged); the
    removed paragraph remains searchable in the BM25 index. Structured titles stay synced.
    """
    rng = random.Random(seed)
    idxs = list(range(len(records)))
    rng.shuffle(idxs)
    n_missing = int(round(len(records) * missing_frac))

    # Build base copies first, then walk shuffled indices until n_missing valid replacements occur.
    out = []
    for r in records:
        nr = dict(r)
        nr["docs"] = list(r["docs"])
        nr["gold"] = list(r["gold"])
        if r.get("titles") is not None:
            nr["titles"] = list(r["titles"])
        nr["full_gold_texts"] = [r["docs"][g] for g in r["gold"]] if r.get("is_answerable", True) else []
        nr["recovery_status"] = "unrecoverable" if not r.get("is_answerable", True) else "initially_complete"
        out.append(nr)

    replaced = 0
    for i in idxs:
        if replaced >= n_missing:
            break
        r = records[i]
        nr = out[i]
        if not (r.get("is_answerable", True) and len(r["gold"]) >= 2):
            continue
        has_titles = r.get("titles") is not None
        doc_counts = Counter(nr["docs"])
        unique_gold = [g for g in r["gold"] if doc_counts[nr["docs"][g]] == 1]
        if not unique_gold:
            continue
        drop_g = rng.choice(unique_gold)
        orig_title = str(r["titles"][drop_g]) if has_titles else None
        existing = set(nr["docs"])

        def _rep_title(cand_doc):
            if doc_to_title and cand_doc in doc_to_title:
                return str(doc_to_title[cand_doc])
            return extract_title(cand_doc)

        replacement = None
        for _ in range(200):
            cand = rng.choice(corpus_docs)
            if cand in existing:
                continue
            if has_titles and _rep_title(cand) == orig_title:
                continue
            replacement = cand
            break
        if replacement is None:
            for cand in corpus_docs:
                if cand in existing:
                    continue
                if has_titles and _rep_title(cand) == orig_title:
                    continue
                replacement = cand
                break
        if replacement is None:
            continue

        nr["removed_gold_idx"] = int(drop_g)
        nr["removed_gold_text"] = nr["docs"][drop_g]
        nr["docs"][drop_g] = replacement
        if has_titles:
            nr["removed_gold_title"] = orig_title
            nr["titles"][drop_g] = _rep_title(replacement)
        nr["gold"] = [g for g in r["gold"] if g != drop_g]
        nr["full_gold_texts"] = [r["docs"][g] for g in r["gold"]]
        nr["recovery_status"] = "recoverable_missing"
        assert nr["removed_gold_text"] not in nr["docs"], "removed_gold_text still present in docs"
        replaced += 1

    return out


def extract_title(doc_text):
    """Best-effort title extraction from 'Title. Paragraph body' format."""
    if ". " in doc_text:
        return doc_text.split(". ", 1)[0].strip()
    return doc_text[:80].strip()
