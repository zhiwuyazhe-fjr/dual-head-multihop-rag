import unittest
import numpy as np

from src.pools import parse, examples, indep_examples, pairs, norm
from src.metrics import (
    normalize_answer,
    exact_match,
    token_f1,
    paragraph_set_f1,
    full_chain_recall,
    binary_f1,
    compute_auroc,
    paired_bootstrap_ci,
    four_cell_decomposition,
    percentile_summary,
)
from src.recovery import BM25Index, build_split_corpus, make_recovery_records
from src.modeling import pack_input, pack_pretokenized, format_selected, replay_trajectory


class FakeTok:
    cls_token_id = 1
    sep_token_id = 2

    def encode(self, part, add_special_tokens=False):
        return [ord(c) for c in part]


def _make_hotpot_row(idx="h1", q="Who directed the film?", answer="SECRET_ANS", n_distractors=4):
    titles = ["Film", "Director"] + [f"Dist{i}" for i in range(n_distractors)]
    sents = [
        ["The film was directed by Alice."],
        ["Alice was born in Ghent in 1970."],
    ] + [[f"Unrelated filler text number {i} " * 2] for i in range(n_distractors)]
    return {
        "id": idx,
        "question": q,
        "answer": answer,
        "type": "bridge",
        "context": {"title": titles, "sentences": sents},
        "supporting_facts": {"title": ["Film", "Director"], "sent_id": [0, 0]},
    }


def _make_musique_row(idx="m1", hops=3, answerable=True, n_sup=None):
    if n_sup is None:
        n_sup = hops if answerable else hops - 1
    paras = []
    for i in range(10):
        paras.append({
            "idx": i,
            "title": f"Entity{i}",
            "paragraph_text": f"Fact text about entity {i} with details.",
            "is_supporting": i < n_sup,
        })
    return {
        "id": idx,
        "question": f"What is the {hops}-hop answer?",
        "answer": "SECRET_MUSIQUE_ANS",
        "answer_aliases": ["ALT_ANS"],
        "answerable": answerable,
        "paragraphs": paras,
        "question_decomposition": [{"question": f"subq {i}"} for i in range(hops)],
    }


def _make_twowiki_row(idx="w1"):
    import json
    ctx = [
        ["Alpha", ["Alpha was directed by Beta."]],
        ["Beta", ["Beta was born in Oslo."]],
        ["Gamma", ["Gamma is a river in Peru."]],
        ["Delta", ["Delta is a mountain in Chile."]],
        ["Epsilon", ["Epsilon is a lake in Finland."]],
    ]
    sf = [["Alpha", 0], ["Beta", 0]]
    return {
        "_id": idx,
        "type": "compositional",
        "question": "Where was Alpha's director born?",
        "context": json.dumps(ctx),
        "supporting_facts": json.dumps(sf),
        "answer": "Oslo",
    }


class TestPoolsAndSupervision(unittest.TestCase):
    def test_parse_all_three_schemas_and_no_leakage(self):
        hp = parse(_make_hotpot_row())
        self.assertEqual(hp["hops"], 2)
        self.assertEqual(len(hp["gold"]), 2)
        self.assertNotIn("SECRET_ANS", " ".join(hp["docs"]) + hp["q"])

        mq_ans = parse(_make_musique_row(hops=3, answerable=True))
        self.assertEqual(mq_ans["hops"], 3)
        self.assertEqual(len(mq_ans["gold"]), 3)
        self.assertIn("ALT_ANS", mq_ans["answers"])
        self.assertNotIn("SECRET_MUSIQUE_ANS", " ".join(mq_ans["docs"]) + mq_ans["q"])

        self.assertIsNone(parse(_make_musique_row(hops=3, answerable=False), allow_unanswerable=False))
        mq_un = parse(_make_musique_row(hops=3, answerable=False), allow_unanswerable=True)
        self.assertFalse(mq_un["is_answerable"])
        self.assertEqual(mq_un["hops"], 3)
        self.assertEqual(len(mq_un["gold"]), 2)

        tw = parse(_make_twowiki_row())
        self.assertEqual(tw["hops"], 2)
        self.assertEqual(tw["kind"], "compositional")
        self.assertEqual(len(tw["docs"]), 5)

    def test_h_plus_1_shortcut_broken(self):
        drop_positions = set()
        for hops in (2, 3, 4):
            r = parse(_make_musique_row(idx=f"m{hops}", hops=hops, answerable=True))
            exs = examples(r, seed=42)
            ind = indep_examples(r, seed=42)
            self.assertEqual(len(exs), len(ind))
            # Check count H+1 has BOTH suff=1 and suff=0 labels!
            h1_labels = {s for pref, cand, g, s in exs if len(pref) + 1 == hops + 1}
            self.assertEqual(h1_labels, {0, 1}, f"Expected balanced H+1 labels for hops={hops}")
            # Balanced count of suff=1 and suff=0 at H+1 (2 pos, 2 neg).
            h1_list = [s for pref, cand, g, s in exs if len(pref) + 1 == hops + 1]
            self.assertEqual(h1_list.count(1), 2)
            self.assertEqual(h1_list.count(0), 2)
            # Duplicate candidate negative exists (exactly 1 intentional [gold[0]], gold[0]).
            dup_negs = [x for x in exs if x[1] in x[0]]
            self.assertEqual(len(dup_negs), 1)
            self.assertEqual(dup_negs[0][2], 0)
            # Every prefix must have strictly distinct indices (no accidental miss == hard2 collision).
            for pref, cand, g, s in exs:
                self.assertEqual(len(pref), len(set(pref)), f"Duplicate inside prefix: {pref}")
            # Aligned indep_examples shares exact gold positive multiset.
            cond_pos = sorted(c for p, c, g, s in exs if g == 1 and c in r["gold"])
            ind_pos = sorted(c for p, c, g, s in ind if g == 1 and c in r["gold"])
            self.assertEqual(cond_pos, ind_pos)
            # Check pairs() randomizes swap position across IDs for 3-hop.
            if hops == 3:
                for qid in range(20):
                    rr = parse(_make_musique_row(idx=f"pos{qid}", hops=3, answerable=True))
                    (pp, _), (np_, _), _ = pairs(rr)
                    diff_idx = [i for i, (a, b) in enumerate(zip(pp, np_)) if a != b]
                    self.assertEqual(len(diff_idx), 1)
                    drop_positions.add(diff_idx[0])
        self.assertEqual(drop_positions, {0, 1}, "pairs() should swap both slot 0 and slot 1")

    def test_structured_titles_preserve_abbreviations(self):
        row = _make_hotpot_row()
        row["context"]["title"][0] = "St. John's"
        row["supporting_facts"]["title"] = ["St. John's", "Director"]
        r = parse(row)
        self.assertIn("St. John's", r["titles"])

    def test_pairs_equal_length_and_same_candidate(self):
        r = parse(_make_musique_row(hops=3))
        (pp, pc), (np_, nc), (rp, rc) = pairs(r)
        self.assertEqual(pc, nc)
        self.assertEqual(pc, rc)
        self.assertEqual(len(pp), len(np_))
        self.assertEqual(len(pp), len(rp))
        self.assertEqual(rp, list(reversed(pp)))
        self.assertTrue(set(pp + [pc]).issubset(set(r["gold"])))
        self.assertFalse(set(np_ + [nc]).issubset(set(r["gold"])))


class TestMetrics(unittest.TestCase):
    def test_qa_and_set_metrics(self):
        self.assertEqual(normalize_answer("The Alice!"), "alice")
        self.assertEqual(exact_match("The Alice.", ["Alice", "Bob"]), 1.0)
        self.assertAlmostEqual(token_f1("Alice Smith", ["Alice Jones"]), 0.5)
        self.assertAlmostEqual(paragraph_set_f1([0, 1, 2], [1, 2]), 0.8)
        self.assertEqual(full_chain_recall([0, 1, 2], [1, 2]), 1.0)
        self.assertEqual(full_chain_recall([0, 1], [1, 2]), 0.0)
        bf = binary_f1([1, 1, 0, 0], [1, 0, 1, 0])
        self.assertAlmostEqual(bf["f1"], 0.5)

    def test_auroc_and_bootstrap_and_four_cell(self):
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(compute_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)
        ci = paired_bootstrap_ci([1, 1, 1, 1], [0, 0, 0, 0], ["a", "a", "b", "b"], n_resamples=200)
        self.assertAlmostEqual(ci["diff_mean"], 1.0)
        self.assertAlmostEqual(ci["ci_low"], 1.0)
        self.assertAlmostEqual(ci["ci_high"], 1.0)
        # Finite-resample corrected p-value is strictly positive: 2 * (0 + 1) / (200 + 1).
        self.assertAlmostEqual(ci["p_value"], 2.0 / 201.0)
        self.assertEqual(ci["tail_count"], 0)
        fc = four_cell_decomposition([
            {"complete": True, "correct": True},
            {"complete": True, "correct": False},
            {"complete": False, "correct": True},
            {"complete": False, "correct": False},
        ])
        self.assertEqual(fc["complete_correct"], 1)
        self.assertEqual(fc["incomplete_correct"], 1)
        ps = percentile_summary([10.0, 20.0, 30.0])
        self.assertAlmostEqual(ps["p50"], 20.0)


class TestRecoveryAndReplay(unittest.TestCase):
    def test_bm25_and_recovery_records(self):
        recs = []
        for i in range(6):
            row = _make_hotpot_row(idx=f"h{i}", n_distractors=3)
            row["context"]["sentences"] = [
                row["context"]["sentences"][0],
                row["context"]["sentences"][1],
                *[[f"Unique distractor text for record {i} slot {j}."] for j in range(3)],
            ]
            recs.append(parse(row))
        bm25, docs = build_split_corpus(recs)
        hits = bm25.search("Alice Ghent born", top_k=2)
        self.assertGreaterEqual(len(hits), 1)
        self.assertIn("Ghent", hits[0][0])
        # Zero-score unrelated queries must return empty list rather than padding with score 0 docs.
        self.assertEqual(bm25.search("zzznonexistenttokenqqq", top_k=5), [])

        rec_out = make_recovery_records(recs, docs, seed=7, missing_frac=0.5)
        missing = [r for r in rec_out if r["recovery_status"] == "recoverable_missing"]
        complete = [r for r in rec_out if r["recovery_status"] == "initially_complete"]
        self.assertEqual(len(missing), 3)
        self.assertEqual(len(complete), 3)
        for m in missing:
            self.assertNotIn(m["removed_gold_text"], m["docs"])
            # Removed gold MUST remain searchable in BM25!
            found = [d for d, _ in bm25.search(m["removed_gold_text"], top_k=5, exclude_docs=m["docs"])]
            self.assertIn(m["removed_gold_text"], found)

    def test_pack_and_replay_trajectory(self):
        tok = FakeTok()
        q = "Q? What is the birthplace?"
        sel = format_selected(["A. " + "x" * 80, "B. " + "y" * 80], [0, 1])
        cand = "C. " + "z" * 120
        ids, (dp, dc) = pack_input(q, sel, cand, tok, max_length=128)
        ids2, (dp2, dc2) = pack_pretokenized(
            tok.encode(q), tok.encode(sel), tok.encode(cand),
            tok.cls_token_id, tok.sep_token_id, max_length=128,
        )
        self.assertEqual(ids, ids2)
        self.assertEqual((dp, dc), (dp2, dc2))
        self.assertLessEqual(len(ids), 128)

        # Also test non-truncated empty-prefix case.
        ids_e, r_e = pack_input("Q?", "", "C. three", tok, max_length=128)
        ids_e2, r_e2 = pack_pretokenized(
            tok.encode("Q?"), [], tok.encode("C. three"),
            tok.cls_token_id, tok.sep_token_id, max_length=128,
        )
        self.assertEqual(ids_e, ids_e2)
        self.assertEqual(r_e, r_e2)

        traj = {
            "steps": [
                {"chosen": 2, "gain": 0.9, "suff": 0.2, "calls": 5, "step_ms": 10.0},
                {"chosen": 4, "gain": 0.8, "suff": 0.85, "calls": 4, "step_ms": 8.0},
                {"chosen": 1, "gain": 0.1, "suff": 0.9, "calls": 3, "step_ms": 6.0},
            ]
        }
        r_suff = replay_trajectory(traj, "suff_stop", threshold=0.7, max_passages=3)
        self.assertEqual(r_suff["selected"], [2, 4])
        self.assertTrue(r_suff["stopped_affirmatively"])
        self.assertFalse(r_suff["budget_exhausted"])
        self.assertEqual(r_suff["calls"], 9)

        r_exh = replay_trajectory(traj, "suff_stop", threshold=0.99, max_passages=3)
        self.assertEqual(r_exh["selected"], [2, 4, 1])
        self.assertFalse(r_exh["stopped_affirmatively"])
        self.assertTrue(r_exh["budget_exhausted"])

        r_gain = replay_trajectory(traj, "gain_stop", threshold=0.5, max_passages=3)
        self.assertEqual(r_gain["selected"], [2, 4])
        self.assertTrue(r_gain["stopped_affirmatively"])

    def test_protected_prompt_hard_cap_and_question_preserved(self):
        from scripts.run_exp_v3 import _build_protected_prompt

        class BoundaryTok:
            """Simulates a tokenizer whose re-encoded truncated prompt expands by +2 tokens."""
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                sys_c = msgs[0]["content"]
                usr_c = msgs[1]["content"]
                return f"<S>{sys_c}</S><U>{usr_c}</U>"

            def encode(self, text, add_special_tokens=False):
                # Each word = 1 token, plus simulate boundary expansion when evidence contains 'X'
                toks = list(text.split())
                if "[1]" in text and "EXPAND" in text:
                    toks.extend(["_b1", "_b2"])
                return toks

            def decode(self, ids, skip_special_tokens=True):
                return " ".join(ids)

        tok = BoundaryTok()
        q = "Who directed the unique target film?"
        sel = ["EXPAND " + " ".join(f"w{i}" for i in range(60))]
        cap = 40
        ptxt, n_tok, was_trunc = _build_protected_prompt(tok, "Answer concisely.", q, sel, max_context_tokens=cap)
        self.assertTrue(was_trunc)
        self.assertLessEqual(n_tok, cap)
        self.assertIn(q, ptxt)


if __name__ == "__main__":
    unittest.main()
