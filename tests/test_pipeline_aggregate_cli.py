"""Offline unit tests for checkpoint, runner, aggregate, and cli."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from benchboard.aggregate import (
    aggregate_mm_ifeval_splits,
    aggregate_multi_if_turns,
    build_stage_comparison_report,
    compute_4way_metrics,
    evaluate_3state_gate,
    paired_bootstrap_delta_ci,
    render_comparison_markdown,
    split_holdout_views,
)
from benchboard.checkpoint import CheckpointLedger, ResumeKey, load_resume_index
from benchboard.cli import build_parser
from benchboard.runner import build_execution_plan


class TestCheckpoint(unittest.TestCase):
    def test_composite_key_no_collisions(self) -> None:
        # AIME avg@8 repeats
        aime_keys = [
            ResumeKey("r1", "aime25", "default", "think_on_xhigh", "q1", repeat_idx=i, turn_idx=0).as_tuple()
            for i in range(8)
        ]
        self.assertEqual(len(set(aime_keys)), 8)

        # Multi-IF 3 turns
        mif_keys = [
            ResumeKey("r1", "multi_if", "en", "think_off", "s1", repeat_idx=0, turn_idx=t).as_tuple()
            for t in (1, 2, 3)
        ]
        self.assertEqual(len(set(mif_keys)), 3)

        # MMMU-Pro variants
        mmmu_keys = [
            ResumeKey("r1", "mmmu_pro", v, "think_on_xhigh", "m1", 0, 0).as_tuple()
            for v in ("standard", "vision_only")
        ]
        self.assertEqual(len(set(mmmu_keys)), 2)

    def test_ledger_append_and_deduplicate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = Path(tmp) / "ledger.jsonl"
            ledger = CheckpointLedger(ledger_path)
            k1 = ResumeKey("r1", "aime25", "default", "think_on_xhigh", "q1", 0, 0)
            k2 = ResumeKey("r1", "aime25", "default", "think_on_xhigh", "q1", 1, 0)
            ledger.append(k1, {"outcome": "I"})
            ledger.append(k1, {"outcome": "C"})  # overwrite latest on reload
            ledger.append(k2, {"outcome": "C"})

            reloaded = load_resume_index(ledger_path)
            self.assertEqual(len(reloaded), 2)
            self.assertEqual(reloaded[k1.as_tuple()]["outcome"], "C")
            self.assertEqual(ledger.filter_pending([k1, k2]), [])


class TestAggregate(unittest.TestCase):
    def test_4way_metrics_and_coverage_gate(self) -> None:
        recs = [{"outcome": "C"}] * 80 + [{"outcome": "I"}] * 10 + [{"outcome": "N"}] * 9 + [{"outcome": "E_INFER"}]
        m = compute_4way_metrics(recs)
        self.assertEqual(m["T"], 100)
        self.assertEqual(m["E"], 1)
        self.assertAlmostEqual(m["effective_coverage"], 0.99)
        self.assertTrue(m["conditional_accuracy_valid"])
        self.assertAlmostEqual(m["accuracy"], 0.80)
        self.assertAlmostEqual(m["hallucination_rate"], 0.10)
        self.assertAlmostEqual(m["abstention_rate"], 0.09)
        self.assertAlmostEqual(m["conditional_accuracy"], 80 / 90)
        self.assertIsNotNone(m["f_score"])

        # Below 99% coverage -> conditional_accuracy gated to None
        recs_low = [{"outcome": "C"}] * 90 + [{"outcome": "E_JUDGE"}] * 2 + [{"outcome": "I"}] * 8
        m_low = compute_4way_metrics(recs_low)
        self.assertFalse(m_low["conditional_accuracy_valid"])
        self.assertIsNone(m_low["conditional_accuracy"])
        self.assertIsNone(m_low["f_score"])

    def test_multi_if_turn_aggregation(self) -> None:
        recs = [
            {"sample_id": "s1", "turn_idx": 1, "passed": True},
            {"sample_id": "s1", "turn_idx": 2, "passed": True},
            {"sample_id": "s1", "turn_idx": 3, "passed": True},
            {"sample_id": "s2", "turn_idx": 1, "passed": True},
            {"sample_id": "s2", "turn_idx": 2, "passed": True},
            {"sample_id": "s2", "turn_idx": 3, "passed": False},
        ]
        res = aggregate_multi_if_turns(recs)
        self.assertAlmostEqual(res["turn_1_accuracy"], 1.0)
        self.assertAlmostEqual(res["turn_2_accuracy"], 1.0)
        self.assertAlmostEqual(res["turn_3_accuracy"], 0.5)
        self.assertAlmostEqual(res["full_3turn_pass_rate"], 0.5)
        self.assertAlmostEqual(res["turn_1_to_3_decay_pp"], 50.0)

    def test_mm_ifeval_and_holdout_splits(self) -> None:
        mm_recs = [
            {"level": "p_level", "outcome": "C"},
            {"level": "c_level", "outcome": "I"},
        ]
        split = aggregate_mm_ifeval_splits(mm_recs)
        self.assertEqual(split["p_level"]["C"], 1)
        self.assertEqual(split["c_level"]["I"], 1)

        ho_recs = [
            {"sample_id": "1", "holdout_role": "fast_overlap"},
            {"sample_id": "2", "holdout_role": "full_only"},
            {"sample_id": "3", "holdout_role": "complement_holdout"},
        ]
        views = split_holdout_views(ho_recs)
        self.assertEqual(len(views["fast_overlap"]), 1)
        self.assertEqual(len(views["holdout_only"]), 2)

    def test_aime_60_item_1_miss_insufficient_evidence(self) -> None:
        # 60 items: baseline gets all 60 right (1.0), candidate misses 1 (1/60 = 1.67 pp drop)
        baseline = [1.0] * 60
        candidate = [0.0] + [1.0] * 59
        ci = paired_bootstrap_delta_ci(baseline, candidate, n_bootstrap=2000, seed=42)
        self.assertAlmostEqual(ci["delta"], -100.0 / 60.0, places=2)
        # CI straddles -1.5 pp (since lower bound is <= -1.67 and upper bound reaches 0.0)
        gate = evaluate_3state_gate(ci["delta"], ci["ci_low"], ci["ci_high"], delta_threshold_pp=1.5)
        self.assertEqual(gate, "INSUFFICIENT_EVIDENCE")

    def test_stage_comparison_report_and_markdown(self) -> None:
        stage_records = {
            "A": [{"pillar": "stem_reasoning", "sample_id": "1", "outcome": "C"}],
            "M": [{"pillar": "stem_reasoning", "sample_id": "1", "outcome": "C"}],
        }
        report = build_stage_comparison_report(stage_records, stages=("A", "M"), baseline_stage="A")
        md = render_comparison_markdown(report)
        self.assertIn("stem_reasoning", md)
        self.assertIn("A -> M", md)


class TestRunner(unittest.TestCase):
    def test_build_execution_plan_with_temp_yaml(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            datasets_yaml = tdir / "datasets.yaml"
            languages_yaml = tdir / "languages.yaml"
            suite_yaml = tdir / "suite.yaml"

            datasets_yaml.write_text(
                """
datasets:
  aime25:
    backend: evalscope
    backend_dataset_id: aime25
    pillar: stem_reasoning
    vision_tier: none
  mm_ifeval:
    backend: vlmevalkit
    backend_dataset_id: MMIFEval
    pillar: instruction_following
    vision_tier: regular
  json_schema_bench:
    backend: custom_adapter
    backend_dataset_id: json_schema_bench
    pillar: instruction_following
    vision_tier: none
""",
                encoding="utf-8",
            )
            languages_yaml.write_text(
                """
fast_8: [es, pt, fr, de, pl, hu, el, ar]
""",
                encoding="utf-8",
            )
            suite_yaml.write_text(
                """
name: unit_suite
language_pack: fast_8
request_budget_cap: 1000
modes:
  think_on_xhigh:
    enable_thinking: true
    temperature: 1.0
  think_off:
    enable_thinking: false
    temperature: 0.7
benchmarks:
  - id: aime25
    estimated_items: 30
    avg_k:
      think_on_xhigh: 8
      think_off: 4
    max_tokens_by_mode:
      think_on_xhigh: 32768
      think_off: 2048
  - id: mm_ifeval
    estimated_items: 100
  - id: json_schema_bench
    estimated_items: 50
    holdout_role: full_only
""",
                encoding="utf-8",
            )
            plan = build_execution_plan(
                suite_yaml,
                datasets_yaml,
                languages_yaml,
                model_name="qwen38-flash-next",
                api_base="http://127.0.0.1:8000",
                dry_run=True,
            )
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["summary"]["evalscope_tasks"], 2)
            self.assertEqual(plan["summary"]["vlmevalkit_tasks"], 2)
            self.assertEqual(plan["summary"]["custom_adapter_tasks"], 2)
            self.assertEqual(plan["summary"]["holdout_only_tasks"], 2)
            self.assertTrue(plan["budgets"]["within_request_cap"])

            jsb = [t for t in plan["tasks"] if t["benchmark"] == "json_schema_bench"]
            self.assertTrue(all(t["disable_constrained_decoding"] for t in jsb))
            self.assertTrue(all(t["holdout_only"] for t in jsb))

            aime_on = [t for t in plan["tasks"] if t["benchmark"] == "aime25" and t["mode"] == "think_on_xhigh"][0]
            self.assertEqual(aime_on["decoding"]["temperature"], 1.0)
            self.assertEqual(aime_on["decoding"]["max_tokens"], 32768)
            self.assertEqual(aime_on["avg_k"], 8)

            aime_off = [t for t in plan["tasks"] if t["benchmark"] == "aime25" and t["mode"] == "think_off"][0]
            self.assertEqual(aime_off["decoding"]["temperature"], 0.7)
            self.assertEqual(aime_off["decoding"]["max_tokens"], 2048)
            self.assertEqual(aime_off["avg_k"], 4)


class TestCLIParser(unittest.TestCase):
    def test_safe_dry_run_defaults(self) -> None:
        parser = build_parser()
        fetch_args = parser.parse_args(["fetch", "--suite", "fast_gate"])
        self.assertTrue(fetch_args.dry_run)
        run_args = parser.parse_args(
            ["run", "--suite", "fast_gate", "--model", "qwen38", "--api-base", "http://127.0.0.1:8000"]
        )
        self.assertTrue(run_args.dry_run)
        ratio_args = parser.parse_args(
            ["recipe", "sample-ratio", "--q-on", "0.7", "--len-on", "3000", "--len-off", "300"]
        )
        self.assertAlmostEqual(ratio_args.q_on, 0.7)


if __name__ == "__main__":
    unittest.main()
