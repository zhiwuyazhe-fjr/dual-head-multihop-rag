"""Text-only HotpotQA pilot cases. Labels are metadata and never part of model inputs."""
from dataclasses import dataclass
from random import Random


@dataclass(frozen=True)
class Item:
    question: str
    selected: str
    candidate: str
    gain: int
    sufficient: int


def columns(obj):
    # Arrow can store a sequence of structs as a struct of sequences.
    if isinstance(obj, list):
        return {key: [r[key] for r in obj] for key in obj[0]} if obj else {}
    return obj


def cases(row):
    ctx = columns(row["context"])
    facts = columns(row["supporting_facts"])
    titles = ctx.get("title", [])
    support = set(facts.get("title", []))
    if len(support) != 2 or len(set(titles)) != len(titles) or not support.issubset(titles):
        return []
    docs = {title: title + ". " + " ".join(sents)
            for title, sents in zip(titles, ctx["sentences"], strict=True)}
    others = sorted(set(titles) - support)
    if len(others) < 2:
        return []
    a, b = sorted(support)
    rng = Random(str(row["id"]))
    if rng.random() < 0.5:
        a, b = b, a
    c = min(others, key=lambda t: abs(len(docs[t]) - len(docs[b])))
    d = min((t for t in others if t != c), key=lambda t: abs(len(docs[t]) - len(docs[a])))
    # The same final candidate b follows a correct or a distractor prefix.
    # Gain here is newly covered gold support, not a learned causal effect.
    pairs = [(None, a), (None, c), (a, b), (a, c), (d, b), (b, a), (c, d)]
    return [Item(row["question"], docs.get(s, ""), docs[x], int(x in support),
                 int(support.issubset({s, x}))) for s, x in pairs]


def encode(item, tokenizer, limit):
    """Pack the prefix and candidate separately to protect candidate tokens."""
    q, s, d = (tokenizer.encode(part, add_special_tokens=False)
               for part in (item.question, item.selected, item.candidate))
    room = limit - len(q) - 4
    if room < 64 or not d:
        raise ValueError("Question too long or empty candidate")
    kept_d = d[:room] if not s else d[:max(room // 2, room - len(s))]
    kept_s = s[:room - len(kept_d)]
    sep = tokenizer.sep_token_id
    ids = [tokenizer.cls_token_id, *q, sep, *kept_s, sep, *kept_d, sep]
    return ids, (len(s) - len(kept_s), len(d) - len(kept_d))
