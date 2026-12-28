"""Offline unit tests for fetch, subsets, adapters, and recipes."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from benchboard.adapters import (
    Include44Adapter,
    JsonSchemaBenchAdapter,
    KaleidoscopeAdapter,
    MMLUProXAdapter,
)
from benchboard.fetch import plan_fetch
from benchboard.recipes import (
    compute_sample_ratio_from_token_target,
    export_decontam_targets,
    validate_recipe,
)
from benchboard.subsets import filter_non_coding_items, freeze_subset_manifest


class TestFetchPlanner(unittest.TestCase):
    def test_gated_fail_fast_without_token_or_local(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "datasets.yaml"
            cfg.write_text(
                "datasets:\n"
                "  gpqa_diamond:\n"
                "    backend: evalscope\n"
                "    hf_repo: Idavidrein/gpqa\n"
                "    revision: main\n"
                "    split: test\n"
                "    gated: true\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError) as ctx:
                plan_fetch(cfg, hf_token="")
            self.assertIn("gpqa_diamond", str(ctx.exception))

            plan = plan_fetch(cfg, hf_token="hf_test_token")
            self.assertTrue(plan["dry_run"])
            self.assertEqual(plan["planned_downloads"], 1)

    def test_gated_ok_when_local_exists(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            local_dir = Path(tmp) / "hle"
            local_dir.mkdir()
            cfg = Path(tmp) / "datasets.yaml"
            cfg.write_text(
                "datasets:\n"
                "  hle:\n"
                "    backend: evalscope\n"
                "    hf_repo: cais/hle\n"
                "    revision: main\n"
                "    split: test\n"
                "    gated: true\n",
                encoding="utf-8",
            )
            plan = plan_fetch(cfg, data_root=tmp, hf_token="")
            self.assertEqual(plan["offline_ready"], 1)
            self.assertEqual(plan["items"][0]["mode"], "offline")


class TestSubsetsAndFilter(unittest.TestCase):
    def test_three_layer_filter_and_group_propagation(self) -> None:
        records = [
            {"sample_id": "s1", "group_id": "g1", "subject": "physics", "question": "What is F=ma?"},
            {"sample_id": "s2", "group_id": "g2", "subject": "computer science", "question": "Big O?"},
            {"sample_id": "s3", "group_id": "g3", "subject": "math", "question": "```python\ndef f(): pass\n```"},
            {
                "sample_id": "s4",
                "group_id": "g4",
                "subject": "mathematics",
                "question": "What is the output of the program in the image?",
                "ocr_text": "#include <stdio.h>\nint main() { printf(\"hi\"); return 0; }",
            },
            {
                "sample_id": "s4_alt",
                "group_id": "g4",
                "subject": "mathematics",
                "question": "Alternate phrasing of the same question.",
            },
            {"sample_id": "s5", "group_id": "g5", "subject": "chemistry", "question": "H2O molar mass?"},
        ]
        kept, excluded = filter_non_coding_items(records, manual_excluded_ids={"s5"})
        kept_ids = [r["sample_id"] for r in kept]
        excl_ids = sorted(r["sample_id"] for r in excluded)
        self.assertEqual(kept_ids, ["s1"])
        self.assertEqual(excl_ids, ["s2", "s3", "s4", "s4_alt", "s5"])

    def test_freeze_subset_manifest_disjoint_holdout(self) -> None:
        records = [
            {"sample_id": f"item_{i}", "group_id": f"g_{i}", "subject": "math" if i % 2 == 0 else "physics"}
            for i in range(10)
        ]
        with tempfile.TemporaryDirectory() as tmp:
            m = freeze_subset_manifest(
                "demo_bench",
                records,
                sample_size=4,
                seed=42,
                stratify_key="subject",
                out_dir=tmp,
            )
            self.assertEqual(m["sample_count"], 4)
            self.assertEqual(m["holdout_count"], 6)
            self.assertTrue(set(m["sample_ids"]).isdisjoint(set(m["holdout_ids"])))
            self.assertIn("[Subset 4/10]", m["display_tags"])
            self.assertTrue((Path(tmp) / "sample_ids.json").exists())
            self.assertTrue((Path(tmp) / "holdout_ids.json").exists())
            self.assertTrue((Path(tmp) / "excluded_ids.json").exists())


class TestAdapters(unittest.TestCase):
    def test_mmlu_prox_and_include(self) -> None:
        m = MMLUProXAdapter()
        recs = m.normalize_records(
            [{"question_id": "1", "question": "Q?", "options": ["a", "b", "c"], "answer": "C", "language": "de"}]
        )
        self.assertTrue(m.score_record(recs[0], "The answer is (C).")["correct"])
        self.assertFalse(m.score_record(recs[0], "A")["correct"])

        inc = Include44Adapter()
        irecs = inc.normalize_records(
            [{"id": "i1", "question": "Q?", "options": ["a", "b", "c", "d"], "answer": 1, "language": "pl"}]
        )
        self.assertEqual(irecs[0]["gold_answer"], "B")
        self.assertTrue(inc.score_record(irecs[0], "B")["correct"])

    def test_kaleidoscope_filters_ocr_code(self) -> None:
        k = KaleidoscopeAdapter()
        raw = [
            {
                "id": "k44",
                "subject": "Mathematics",
                "question": "What does this print?",
                "ocr_text": "ANSI C\nint main() { return 0; }",
                "answer": "A",
            },
            {
                "id": "k45",
                "subject": "Physics",
                "question": "Find acceleration.",
                "ocr_text": "m = 2 kg, F = 10 N",
                "answer": "B",
            },
        ]
        kept, excluded = k.normalize_records(raw, return_excluded=True)
        self.assertEqual([r["sample_id"] for r in kept], ["k45"])
        self.assertEqual([r["sample_id"] for r in excluded], ["k44"])

    def test_json_schema_bench_free_gen_only(self) -> None:
        adapter = JsonSchemaBenchAdapter()
        with self.assertRaises(ValueError):
            adapter.normalize_records([], constrained_decoding=True)

        recs = adapter.normalize_records(
            [
                {
                    "id": "j1",
                    "prompt": "Return JSON",
                    "schema": {
                        "type": "object",
                        "required": ["name", "count"],
                        "properties": {
                            "name": {"type": "string"},
                            "count": {"type": "integer", "minimum": 1},
                        },
                        "additionalProperties": False,
                    },
                }
            ]
        )
        ok = adapter.score_record(recs[0], '```json\n{"name": "ok", "count": 3}\n```')
        self.assertTrue(ok["correct"])
        self.assertFalse(ok["constrained_decoding"])

        bad = adapter.score_record(recs[0], '{"name": "ok", "count": 0}')
        self.assertFalse(bad["correct"])


class TestRecipes(unittest.TestCase):
    def test_sample_ratio_formula(self) -> None:
        r10 = compute_sample_ratio_from_token_target(0.70, 3000, 300)
        self.assertAlmostEqual(r10, 4.2857142857, places=5)
        r20 = compute_sample_ratio_from_token_target(0.70, 6000, 300)
        self.assertAlmostEqual(r20, 8.5714285714, places=5)

    def test_validate_recipe_guardrails(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            bad = Path(tmp) / "bad.yaml"
            bad.write_text(
                "stage: sft\n"
                "pillar_weights:\n"
                "  a: 0.6\n"
                "  b: 0.5\n"
                "distill_tier_caps:\n"
                "  tier3_max_share: 0.45\n"
                "sources:\n"
                "  - hf_repo: Wangjing1551/LogoDet-3K-Dataset\n"
                "    enabled: true\n"
                "    license_status: approved\n"
                "  - hf_repo: nvidia/Nemotron-Post-Training-Dataset-v2\n"
                "  - hf_repo: nvidia/Nemotron-System-User-Instruction-Hierarchy-v1\n",
                encoding="utf-8",
            )
            res = validate_recipe(bad)
            self.assertFalse(res["valid"])
            self.assertGreaterEqual(len(res["errors"]), 5)

            vert = Path(tmp) / "vertical.yaml"
            vert.write_text(
                "stage: vertical_ip_brand\n"
                "is_vertical_pool: true\n"
                "adds_eval_pillar: false\n"
                "deducts_general_quota: false\n"
                "sources:\n"
                "  - hf_repo: Wangjing1551/LogoDet-3K-Dataset\n"
                "    enabled: false\n"
                "    license_status: candidate_only\n",
                encoding="utf-8",
            )
            vres = validate_recipe(vert)
            self.assertTrue(vres["valid"])

    def test_export_decontam_targets(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = Path(tmp) / "datasets.yaml"
            cfg.write_text(
                "datasets:\n"
                "  ifeval:\n"
                "    pillar: instruction_following\n"
                "    hf_repo: opencompass/ifeval\n"
                "    split: test\n"
                "  gpqa_diamond:\n"
                "    pillar: science_reasoning\n"
                "    hf_repo: Idavidrein/gpqa\n"
                "    split: test\n",
                encoding="utf-8",
            )
            targets = export_decontam_targets(cfg)
            self.assertEqual([t["benchmark"] for t in targets], ["gpqa_diamond", "ifeval"])


if __name__ == "__main__":
    unittest.main()
