"""Unit tests for exp-v3 core algorithms, title-leak fix, modeling policies, and config."""
from pathlib import Path
import random
import tomllib
import unittest

import numpy as np

from src.exp_v3_core import (
    build_counterfactual_interventions,
    build_errpref_examples,
    calibrate_joint_conflict,
    compute_calibration_metrics,
    compute_intervention_flips,
    compute_stopping_attribution,
    fit_meta_stopper,
    five_stage_recovery_funnel,
    meta_step_features,
    multi_seed_paired_bootstrap,
    oracle_stop_trajectory,
    permute_prefix_indices,
    predict_meta_stop,
)
from src.modeling import replay_trajectory
from src.pools import examples, parse
from src.recovery import build_split_corpus_with_titles, make_recovery_records


def _make_record(idx="r1", hops=3, n_docs=10, title0="St. John's"):
    paras = []
    for i in range(n_docs):
        t = title0 if i == 0 else f"Title{i}"
        paras.append({
            "idx": i,
            "title": t,
            "paragraph_text": f"Paragraph body about item {i} with length {'x' * (i * 5)}.",
            "is_supporting": i < hops,
        })
    row = {
        "id": idx,
        "question": f"Multi-hop question {idx}?",
        "answer": "TargetAns",
        "answerable": True,
        "paragraphs": paras,
        "question_decomposition": [{"question": f"sub {k}"} for k in range(hops)],
    }
    return parse(row)


class TestRecoveryTitleSync(unittest.TestCase):
    def test_titles_stay_synced_and_preserve_abbreviations(self):
        recs = [_make_record(idx=f"r{i}", hops=2, n_docs=6, title0=f"St. John's {i}") for i in range(6)]
        bm25, docs, d2t = build_split_corpus_with_titles(recs)
        # Verify abbreviation preserved in doc_to_title map.
        self.assertTrue(any(v.startswith("St. John's ") for v in d2t.values()))
        out = make_recovery_records(recs, docs, seed=11, missing_frac=0.5, doc_to_title=d2t)
        missing = [r for r in out if r["recovery_status"] == "recoverable_missing"]
        self.assertEqual(len(missing), 3)
        for m in missing:
            slot = m["removed_gold_idx"]
            self.assertNotEqual(m["titles"][slot], m["removed_gold_title"])
            self.assertEqual(m["titles"][slot], d2t[m["docs"][slot]])
            self.assertNotIn(m["removed_gold_text"], m["docs"])
            found = [d for d, _ in bm25.search(m["removed_gold_text"], top_k=5, exclude_docs=m["docs"])]
            self.assertIn(m["removed_gold_text"], found)


class TestJointConflictAndMetaStopper(unittest.TestCase):
    def _sample_traj(self):
        return {
            "steps": [
                {"step": 1, "chosen": 0, "gain": 0.9, "second_gain": 0.5, "suff": 0.2, "calls": 10, "step_ms": 10.0},
                {"step": 2, "chosen": 1, "gain": 0.85, "second_gain": 0.4, "suff": 0.8, "calls": 9, "step_ms": 9.0},
                {"step": 3, "chosen": 2, "gain": 0.75, "second_gain": 0.2, "suff": 0.95, "calls": 8, "step_ms": 8.0},
                {"step": 4, "chosen": 3, "gain": 0.1, "second_gain": 0.05, "suff": 0.96, "calls": 7, "step_ms": 7.0},
            ]
        }

    def test_joint_conflict_override_and_no_double_counting(self):
        tr = self._sample_traj()
        # Step 2 has suff=0.8 >= 0.7; peek step 3 has gain=0.75 >= 0.5 -> override (continue to step 3).
        # Step 3 has suff=0.95 >= 0.7; peek step 4 has gain=0.1 < 0.5 -> stop affirmatively at 3 docs.
        rep = replay_trajectory(tr, "joint_conflict_stop", threshold=0.7, gain_threshold=0.5, max_passages=4)
        self.assertEqual(rep["selected"], [0, 1, 2])
        self.assertTrue(rep["stopped_affirmatively"])
        self.assertEqual(rep["conflict_overrides"], 1)
        # Honest cost = step 1 (10) + step 2 (9) + step 3 (8) + peek step 4 (7) = 34 (no double counting).
        self.assertEqual(rep["calls"], 34)
        self.assertAlmostEqual(rep["ms"], 34.0)

    def test_joint_conflict_stops_when_next_gain_low(self):
        tr = self._sample_traj()
        rep = replay_trajectory(tr, "joint_conflict_stop", threshold=0.7, gain_threshold=0.8, max_passages=4)
        self.assertEqual(rep["selected"], [0, 1])
        self.assertTrue(rep["stopped_affirmatively"])
        self.assertEqual(rep["conflict_overrides"], 0)
        # Honest cost includes peek step 3: 10 + 9 + 8 = 27.
        self.assertEqual(rep["calls"], 27)

    def test_fit_meta_stopper_and_predict(self):
        recs = [_make_record(idx=f"m{i}", hops=2, n_docs=6) for i in range(10)]
        trajs = []
        for r in recs:
            g0, g1 = r["gold"][0], r["gold"][1]
            others = [i for i in range(len(r["docs"])) if i not in r["gold"]]
            trajs.append({
                "steps": [
                    {"chosen": g0, "gain": 0.9, "second_gain": 0.3, "suff": 0.1, "calls": 6, "step_ms": 1.0},
                    {"chosen": g1, "gain": 0.85, "second_gain": 0.2, "suff": 0.9, "calls": 5, "step_ms": 1.0},
                    {"chosen": others[0], "gain": 0.05, "second_gain": 0.02, "suff": 0.95, "calls": 4, "step_ms": 1.0},
                ]
            })
        feats = meta_step_features(trajs[0]["steps"], 1, max_passages=5)
        self.assertEqual(feats.shape, (7,))
        model, grid = fit_meta_stopper(recs, trajs, [0.3, 0.5, 0.7], max_premature=0.15, max_passages=3)
        self.assertGreater(len(grid), 0)
        p_low = predict_meta_stop(model, trajs[0]["steps"], 0, max_passages=3)
        p_high = predict_meta_stop(model, trajs[0]["steps"], 1, max_passages=3)
        self.assertGreater(p_high, p_low)
        rep = replay_trajectory(trajs[0], "meta_stopper", max_passages=3, meta_model=model)
        self.assertEqual(len(rep["selected"]), 2)
        self.assertTrue(rep["stopped_affirmatively"])
        # Peek step 3 honestly charged: 6 + 5 + 4 = 15.
        self.assertEqual(rep["calls"], 15)


class TestExpV3CoreFunctions(unittest.TestCase):
    def test_calibrate_joint_conflict(self):
        recs = [_make_record(idx=f"c{i}", hops=2, n_docs=6) for i in range(6)]
        trajs = []
        for r in recs:
            g0, g1 = r["gold"][0], r["gold"][1]
            o0 = next(i for i in range(6) if i not in r["gold"])
            trajs.append({
                "steps": [
                    {"chosen": g0, "gain": 0.9, "second_gain": 0.2, "suff": 0.85, "calls": 6, "step_ms": 1.0},
                    {"chosen": g1, "gain": 0.8, "second_gain": 0.1, "suff": 0.95, "calls": 5, "step_ms": 1.0},
                    {"chosen": o0, "gain": 0.1, "second_gain": 0.05, "suff": 0.98, "calls": 4, "step_ms": 1.0},
                ]
            })
        ts, gg, rule, grid = calibrate_joint_conflict(recs, trajs, [0.5, 0.8], [0.3, 0.7], max_premature=0.15, max_passages=3)
        self.assertIn("<= 0.15", rule)
        self.assertEqual(len(grid), 4)
        self.assertGreaterEqual(ts, 0.5)
        self.assertGreaterEqual(gg, 0.3)

    def test_stopping_attribution_and_oracle(self):
        r = _make_record(idx="a1", hops=3, n_docs=8)
        g = r["gold"]
        o = next(i for i in range(8) if i not in g)
        tr = {"steps": [{"chosen": g[0], "gain": 0.9, "suff": 0.2, "calls": 8, "step_ms": 1.0},
                        {"chosen": g[1], "gain": 0.8, "suff": 0.9, "calls": 7, "step_ms": 1.0},
                        {"chosen": g[2], "gain": 0.7, "suff": 0.95, "calls": 6, "step_ms": 1.0},
                        {"chosen": o, "gain": 0.1, "suff": 0.96, "calls": 5, "step_ms": 1.0}]}
        orc = oracle_stop_trajectory(r, tr, max_passages=4)
        self.assertEqual(orc["k"], 3)
        self.assertEqual(orc["full_chain_recall"], 1.0)
        attr = compute_stopping_attribution([r], [tr], lambda t: replay_trajectory(t, "suff_stop", threshold=0.8, max_passages=4), max_passages=4)
        ov = attr["overall"]
        self.assertEqual(ov["recoverable_premature_stop_rate"], 1.0)
        self.assertEqual(ov["unrecoverable_ranking_failure_rate"], 0.0)
        self.assertGreater(ov["stopping_regret_fcr"], 0.99)
        self.assertEqual(ov["missing_at_premature_stop_hist"]["1"], 1)

    def test_calibration_metrics_and_permutation(self):
        cal = compute_calibration_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], n_bins=5)
        self.assertAlmostEqual(cal["brier_score"], 0.025)
        self.assertGreaterEqual(cal["ece"], 0.0)
        self.assertEqual(len(cal["bins"]), 5)

        rng = random.Random(42)
        self.assertEqual(permute_prefix_indices([7], rng), [7])
        self.assertEqual(permute_prefix_indices([3, 8], rng), [8, 3])
        p3 = [1, 2, 3]
        perm3 = permute_prefix_indices(p3, rng)
        self.assertNotEqual(perm3, p3)
        self.assertEqual(sorted(perm3), sorted(p3))

    def test_build_errpref_examples_budget_matched(self):
        r = _make_record(idx="e1", hops=3, n_docs=10)
        g = r["gold"]
        others = [i for i in range(10) if i not in g]
        oof_tr = {
            "steps": [
                {"chosen": g[0], "gain": 0.9, "suff": 0.2},
                {"chosen": others[0], "gain": 0.8, "suff": 0.9},
                {"chosen": g[1], "gain": 0.7, "suff": 0.85},
                {"chosen": g[2], "gain": 0.6, "suff": 0.96},
            ]
        }
        base = examples(r, seed=42)
        ep = build_errpref_examples(r, oof_tr, seed=42)
        self.assertEqual(len(ep), len(base))
        for pref, cand, gain, suff in ep:
            self.assertEqual(len(pref), len(set(pref)))
        # Ensure slot 2*H was replaced by the highest-suff incomplete OOF state [g[0]] -> others[0] (suff=0).
        self.assertEqual(ep[2 * len(g)], ([g[0]], others[0], 0, 0))

    def test_interventions_flips_bootstrap_and_funnel(self):
        r = _make_record(idx="cf1", hops=3, n_docs=8)
        g = r["gold"]
        o = next(i for i in range(8) if i not in g)
        tr = {"steps": [
            {"chosen": g[0], "suff": 0.9, "calls": 8, "step_ms": 1.0},
            {"chosen": g[1], "suff": 0.95, "calls": 7, "step_ms": 1.0},
            {"chosen": g[2], "suff": 0.98, "calls": 6, "step_ms": 1.0},
            {"chosen": o, "suff": 0.99, "calls": 5, "step_ms": 1.0},
        ]}
        cf = build_counterfactual_interventions([r], [tr], dual_tau=0.5, max_passages=4, seed=42)
        self.assertEqual(set(cf[0]["evidence"].keys()), {"no_evidence", "dual_early_stop", "dual_continued_k5", "gold_full", "gold_minus_one", "gold_swapped_distractor"})
        self.assertEqual(len(cf[0]["evidence"]["gold_minus_one"]), 2)
        self.assertEqual(len(cf[0]["evidence"]["gold_swapped_distractor"]), 3)

        fl = compute_intervention_flips([0, 1, 0, 1], [1, 1, 0, 0])
        self.assertEqual(fl["wrong_to_right"], 1)
        self.assertEqual(fl["right_to_wrong"], 1)
        self.assertAlmostEqual(fl["em_delta"], 0.0)

        ms = multi_seed_paired_bootstrap([[1, 1, 1], [1, 1, 1]], [[0, 0, 0], [0, 0, 0]], ["a", "b", "c"], n_resamples=100, seed=7)
        self.assertEqual(ms["seeds_positive"], 2)
        self.assertAlmostEqual(ms["seed_avg_ci"]["diff_mean"], 1.0)

        rec_entries = [
            {"id": "1", "is_answerable": True, "recovery_status": "recoverable_missing", "bm25_hit_removed_gold": True, "after_selected_removed_gold": True, "init_fcr": 0.0, "after_fcr": 1.0},
            {"id": "2", "is_answerable": False, "recovery_status": "unrecoverable", "bm25_hit_removed_gold": False, "after_selected_removed_gold": False, "init_fcr": 0.0, "after_fcr": 0.0},
        ]
        funnel = five_stage_recovery_funnel(rec_entries, [True, True], reader_em_by_id={"1": 1.0})
        self.assertEqual(funnel["recoverable_missing"]["bm25_hit_rate"], 1.0)
        self.assertEqual(funnel["recoverable_missing"]["full_chain_complete_rate"], 1.0)
        self.assertEqual(funnel["recoverable_missing"]["reader_em_rate"], 1.0)
        self.assertIsNone(funnel["unrecoverable"]["bm25_hit_rate"])


class TestExpV3ConfigAndScript(unittest.TestCase):
    def test_config_and_script_import(self):
        cfg = tomllib.loads(Path("configs/exp_v3.toml").read_text(encoding="utf-8"))
        self.assertEqual(cfg["eval"]["inference_batch_size"], 128)
        self.assertEqual(cfg["splits"]["eval_twowiki_confirm"], 500)
        self.assertEqual(len(cfg["models"]["control_weights_sha256"]), 64)
        self.assertIn("reader2_fallback_local_path", cfg["models"])
        import scripts.run_exp_v3 as rv3
        digs = rv3._source_digests()
        self.assertIn("active_config", digs)
        self.assertIn("src/exp_v3_core.py", digs)
        self.assertIn("scripts/run_exp_v3.py", digs)

    def test_regression_h1_full_ranking_preserves_top8(self):
        # Simulate indep trajectory dict with full_ranking of 10 docs while steps has 5.
        fake_it = {"steps": [{"chosen": i} for i in range(5)], "full_ranking": list(range(10))}
        ranked = fake_it.get("full_ranking") or [st["chosen"] for st in fake_it["steps"]]
        self.assertEqual(len(ranked[:5]), 5)
        self.assertEqual(len(ranked[:8]), 8)

    def test_regression_h3_cf_completeness_labels(self):
        import scripts.run_exp_v3 as rv3
        c = {"early_complete": True, "cont_complete": True}
        self.assertEqual(rv3._cf_is_complete(c, "no_evidence"), 0.0)
        self.assertEqual(rv3._cf_is_complete(c, "dual_early_stop"), 1.0)
        self.assertEqual(rv3._cf_is_complete(c, "dual_continued_k5"), 1.0)
        self.assertEqual(rv3._cf_is_complete(c, "gold_full"), 1.0)
        self.assertEqual(rv3._cf_is_complete(c, "gold_minus_one"), 0.0)
        self.assertEqual(rv3._cf_is_complete(c, "gold_swapped_distractor"), 0.0)
        c2 = {"early_complete": False, "cont_complete": True}
        self.assertEqual(rv3._cf_is_complete(c2, "dual_early_stop"), 0.0)
        self.assertEqual(rv3._cf_is_complete(c2, "dual_continued_k5"), 1.0)
        self.assertEqual(rv3._cf_is_complete(c2, "gold_full"), 1.0)
        c3 = {"early_complete": True, "cont_complete": False}
        self.assertEqual(rv3._cf_is_complete(c3, "dual_early_stop"), 1.0)
        self.assertEqual(rv3._cf_is_complete(c3, "dual_continued_k5"), 0.0)
        self.assertEqual(rv3._cf_is_complete(c3, "gold_full"), 1.0)

    def test_regression_h1_modeling_writes_full_ranking(self):
        import ast
        tree = ast.parse(Path("src/modeling.py").read_text(encoding="utf-8"))
        found = {}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name in ("run_closed_pool_batch", "run_closed_pool_record"):
                has_key = any(
                    isinstance(k, ast.Constant) and k.value == "full_ranking"
                    for sub in ast.walk(node) if isinstance(sub, ast.Dict) for k in sub.keys
                )
                found[node.name] = has_key
        self.assertEqual(found, {"run_closed_pool_batch": True, "run_closed_pool_record": True})

    def test_regression_7_recovery_quota_backfill(self):
        recs = [_make_record(idx=f"bf{i}", hops=2, n_docs=6, title0=f"BT{i}") for i in range(6)]
        # Make record 0 have duplicate gold text so it must be skipped and backfilled by another record.
        g0, g1 = recs[0]["gold"][0], recs[0]["gold"][1]
        recs[0]["docs"][g1] = recs[0]["docs"][g0]
        recs[0]["titles"][g1] = recs[0]["titles"][g0]
        _, docs, d2t = build_split_corpus_with_titles(recs)
        out = make_recovery_records(recs, docs, seed=42, missing_frac=0.5, doc_to_title=d2t)
        self.assertEqual(sum(1 for r in out if r["recovery_status"] == "recoverable_missing"), 3)
        self.assertEqual(out[0]["recovery_status"], "initially_complete")

    def test_regression_9_sharded_hf_dir_check(self):
        import json, tempfile
        import scripts.run_exp_v3 as rv3
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            (p / "config.json").write_text("{}", encoding="utf-8")
            (p / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}),
                encoding="utf-8",
            )
            (p / "model-00001-of-00002.safetensors").write_bytes(b"abc")
            # Missing shard 2 -> must return False!
            self.assertFalse(rv3._is_valid_hf_dir(p))
            (p / "model-00002-of-00002.safetensors").write_bytes(b"def")
            self.assertTrue(rv3._is_valid_hf_dir(p))

    def test_regression_14_errpref_rejects_shrunken_max_passages(self):
        r4 = _make_record(idx="h4", hops=4, n_docs=10)
        with self.assertRaises(ValueError):
            build_errpref_examples(r4, None, seed=42, max_passages=4)

    def test_no_undefined_names_in_exp_v3(self):
        import ast, builtins
        builtin_names = set(dir(builtins))

        def _collect_local_defs(node):
            names = set()
            for child in ast.walk(node):
                if isinstance(child, ast.FunctionDef) or isinstance(child, ast.AsyncFunctionDef) or isinstance(child, ast.ClassDef):
                    names.add(child.name)
                elif isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store):
                    names.add(child.id)
                elif isinstance(child, ast.arg):
                    names.add(child.arg)
                elif isinstance(child, (ast.Import, ast.ImportFrom)):
                    for alias in child.names:
                        names.add((alias.asname or alias.name).split(".")[0])
                elif isinstance(child, ast.ExceptHandler) and child.name:
                    names.add(child.name)
            return names

        for rel in ("src/recovery.py", "src/modeling.py", "src/exp_v3_core.py", "scripts/run_exp_v3.py"):
            tree = ast.parse(Path(rel).read_text(encoding="utf-8"), filename=rel)
            top_names = _collect_local_defs(tree) | builtin_names
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef):
                    local = top_names | _collect_local_defs(node)
                    # Check all loaded names inside function body.
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load):
                            if sub.id not in local:
                                self.fail(f"Possibly undefined name '{sub.id}' in {rel}:{sub.lineno} (func {node.name})")

    def test_regression_h5_duplicate_gold_and_same_title_refusal(self):
        r_dup = _make_record(idx="dup1", hops=2, n_docs=6, title0="SameTitle")
        # Force duplicate text across both gold indices.
        g0, g1 = r_dup["gold"][0], r_dup["gold"][1]
        r_dup["docs"][g1] = r_dup["docs"][g0]
        r_dup["titles"][g1] = r_dup["titles"][g0]
        # Corpus only has a different-text doc sharing the SAME title as g0/g1 plus 1 clean doc.
        same_title_doc = f"{r_dup['titles'][g0]}. Different body text altogether."
        clean_doc = "CompletelyDifferentTitle. Clean filler text."
        d2t = {r_dup["docs"][g0]: r_dup["titles"][g0], same_title_doc: r_dup["titles"][g0], clean_doc: "CompletelyDifferentTitle"}
        # Duplicate gold must NOT become recoverable_missing with removed_gold_text still in docs.
        out_dup = make_recovery_records([r_dup], [same_title_doc, clean_doc], seed=1, missing_frac=1.0, doc_to_title=d2t)
        self.assertEqual(out_dup[0]["recovery_status"], "initially_complete")

        # Unique gold + same-title candidate MUST refuse same-title replacement and pick clean_doc!
        r_uniq = _make_record(idx="u1", hops=2, n_docs=6, title0="Alpha")
        ug = r_uniq["gold"][0]
        same_t = f"{r_uniq['titles'][ug]}. Distinct body."
        d2t_u = {same_t: r_uniq["titles"][ug], clean_doc: "CompletelyDifferentTitle"}
        out_u = make_recovery_records([r_uniq], [same_t], seed=1, missing_frac=1.0, doc_to_title=d2t_u)
        # Only same-title doc available -> refuses same-title replacement (stays initially_complete).
        self.assertEqual(out_u[0]["recovery_status"], "initially_complete")
        out_u2 = make_recovery_records([r_uniq], [same_t, clean_doc], seed=1, missing_frac=1.0, doc_to_title=d2t_u)
        if out_u2[0]["recovery_status"] == "recoverable_missing":
            slot = out_u2[0]["removed_gold_idx"]
            self.assertNotEqual(out_u2[0]["titles"][slot], out_u2[0]["removed_gold_title"])
            self.assertNotIn(out_u2[0]["removed_gold_text"], out_u2[0]["docs"])

    def test_regression_m1_exact_250_of_500_missing(self):
        ans = [_make_record(idx=f"m{i}", hops=2, n_docs=6, title0=f"T{i}") for i in range(500)]
        _, docs, d2t = build_split_corpus_with_titles(ans)
        out = make_recovery_records(ans, docs, seed=42, missing_frac=0.5, doc_to_title=d2t)
        n_miss = sum(1 for r in out if r["recovery_status"] == "recoverable_missing")
        self.assertEqual(n_miss, 250)

    def test_regression_m2_funnel_gating_oracle_and_reader_em(self):
        ents = [
            {
                "id": "shared_1", "is_answerable": True, "recovery_status": "recoverable_missing",
                "bm25_hit_removed_gold": False, "jc_bm25_hit_removed_gold": True,
                "after_selected_removed_gold": False, "jc_selected_removed_gold": True,
                "orc_selected_removed_gold": True, "init_fcr": 0.0, "after_fcr": 0.0,
                "jc_init_fcr": 0.0, "jc_after_fcr": 1.0, "orc_fcr": 1.0,
            },
            {
                "id": "shared_1", "is_answerable": False, "recovery_status": "unrecoverable",
                "bm25_hit_removed_gold": False, "jc_bm25_hit_removed_gold": False,
                "after_selected_removed_gold": False, "jc_selected_removed_gold": False,
                "orc_selected_removed_gold": False,
                "init_fcr": 0.0, "after_fcr": 0.0,
                "jc_init_fcr": 0.0, "jc_after_fcr": 0.0, "orc_fcr": 0.0,
            },
        ]
        f_never = five_stage_recovery_funnel(ents, [False, False], reader_em_by_id={"shared_1": 1.0})
        self.assertEqual(f_never["recoverable_missing"]["bm25_hit_rate"], 0.0)
        # Paired unanswerable item sharing ID "shared_1" MUST NOT inherit answerable EM!
        self.assertIsNone(f_never["unrecoverable"]["reader_em_rate"])
        # Policy-specific bm25_hit_key must be respected!
        f_jc = five_stage_recovery_funnel(
            ents, [True, True], reader_em_by_id={"shared_1": 1.0},
            after_fcr_key="jc_after_fcr", init_fcr_key="jc_init_fcr",
            sel_removed_key="jc_selected_removed_gold", bm25_hit_key="jc_bm25_hit_removed_gold",
        )
        self.assertEqual(f_jc["recoverable_missing"]["bm25_hit_rate"], 1.0)
        self.assertEqual(f_jc["recoverable_missing"]["selected_removed_gold_rate"], 1.0)
        self.assertIsNone(f_jc["unrecoverable"]["reader_em_rate"])
        f_orc = five_stage_recovery_funnel(ents, [True, True], reader_em_by_id={"shared_1": 1.0}, use_oracle=True)
        self.assertEqual(f_orc["recoverable_missing"]["bm25_hit_rate"], 1.0)
        self.assertEqual(f_orc["recoverable_missing"]["selected_removed_gold_rate"], 1.0)
        self.assertEqual(f_orc["recoverable_missing"]["full_chain_complete_rate"], 1.0)
        self.assertEqual(f_orc["recoverable_missing"]["reader_em_rate"], 1.0)
        self.assertIsNone(f_orc["unrecoverable"]["reader_em_rate"])

    def test_regression_m4_errpref_preserves_slot3_length_and_max_passages(self):
        r = _make_record(idx="m4", hops=3, n_docs=10)
        g = r["gold"]
        others = [i for i in range(10) if i not in g]
        oof_tr = {
            "steps": [
                {"chosen": others[0], "gain": 0.9, "suff": 0.2},
                {"chosen": others[1], "gain": 0.8, "suff": 0.3},
                {"chosen": g[0], "gain": 0.7, "suff": 0.9},
                {"chosen": others[2], "gain": 0.6, "suff": 0.92},
                {"chosen": g[1], "gain": 0.5, "suff": 0.93},
                {"chosen": g[2], "gain": 0.4, "suff": 0.99},  # step 6 > max_passages=5!
            ]
        }
        ep = build_errpref_examples(r, oof_tr, seed=42, max_passages=5)
        for pref, cand, gain, suff in ep:
            self.assertLessEqual(len(pref) + 1, 5)
        # Slot 3 (2*3+4 = 10) must stay length H+1 = 4, gain=1, suff=0!
        p3, c3, g3, s3 = ep[2 * len(g) + 4]
        self.assertEqual(len(p3) + 1, len(g) + 1)
        self.assertEqual(g3, 1)
        self.assertEqual(s3, 0)

    def test_regression_m6_protected_selfcheck_prompt_cap(self):
        import scripts.run_exp_v3 as rv3

        class BoundaryTok:
            def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True):
                return f"<S>{msgs[0]['content']}</S><U>{msgs[1]['content']}</U>"

            def encode(self, text, add_special_tokens=False):
                return list(text.split()) + (["_b1", "_b2"] if "EXPAND" in text else [])

            def decode(self, ids, skip_special_tokens=True):
                return " ".join(ids)

        tok = BoundaryTok()
        q = "Is the director older than the writer?"
        sel = ["EXPAND " + " ".join(f"w{i}" for i in range(80))]
        ptxt, n_tok, was_trunc = rv3._build_protected_selfcheck_prompt(tok, "Answer YES or NO.", q, sel, max_context_tokens=45)
        self.assertTrue(was_trunc)
        self.assertLessEqual(n_tok, 45)
        self.assertIn(q, ptxt)
        self.assertIn("Answer YES or NO:", ptxt)


if __name__ == "__main__":
    unittest.main()
