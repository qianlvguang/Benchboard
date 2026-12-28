"""Offline unit tests for Benchboard I/O utilities and YAML configs."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from benchboard.io_utils import (
    REPO_ROOT,
    append_jsonl,
    dump_json,
    load_json,
    load_yaml,
    read_jsonl,
    sha256_bytes,
    sha256_file,
    sha256_text,
)


class TestIOUtils(unittest.TestCase):
    def test_repo_root_points_to_benchboard(self) -> None:
        self.assertTrue((REPO_ROOT / "configs").is_dir())
        self.assertTrue((REPO_ROOT / "benchboard").is_dir())

    def test_sha256_helpers(self) -> None:
        self.assertEqual(sha256_bytes(b"abc"), sha256_text("abc"))
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "sample.bin"
            p.write_bytes(b"abc")
            self.assertEqual(sha256_file(p), sha256_bytes(b"abc"))

    def test_json_and_jsonl_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jp = Path(tmp) / "nested" / "data.json"
            payload = {"model": "Qwen3.8-Flash-Next", "ok": True, "scores": [1, 2.5]}
            dump_json(jp, payload)
            self.assertEqual(load_json(jp), payload)

            jl = Path(tmp) / "records.jsonl"
            append_jsonl(jl, {"id": 1, "text": "hello"})
            append_jsonl(jl, {"id": 2, "text": "world"})
            self.assertEqual(
                read_jsonl(jl),
                [{"id": 1, "text": "hello"}, {"id": 2, "text": "world"}],
            )

    def test_load_yaml_literal_block_and_inline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            yp = Path(tmp) / "test.yaml"
            yp.write_text(
                "\n".join(
                    [
                        "# comment",
                        "flag: true",
                        "count: 42",
                        "ratio: 0.70",
                        "empty: null",
                        "items: [es, pt, fr]",
                        "inline_map: {a: 1, b: two}",
                        "note: |",
                        "  line one",
                        "  line two",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            data = load_yaml(yp)
            self.assertIs(data["flag"], True)
            self.assertEqual(data["count"], 42)
            self.assertAlmostEqual(data["ratio"], 0.70)
            self.assertIsNone(data["empty"])
            self.assertEqual(data["items"], ["es", "pt", "fr"])
            self.assertEqual(data["inline_map"], {"a": 1, "b": "two"})
            self.assertEqual(data["note"], "line one\nline two\n")


class TestConfigs(unittest.TestCase):
    def test_datasets_yaml_schema_and_adapters(self) -> None:
        cfg = load_yaml(REPO_ROOT / "configs" / "datasets.yaml")
        datasets = cfg["datasets"]
        required_fields = {
            "backend",
            "backend_dataset_id",
            "hf_repo",
            "revision",
            "split",
            "gated",
            "pillar",
            "vision_tier",
            "judge_protocol",
            "local_path_override",
        }
        pillars = set()
        adapters = set()
        for name, entry in datasets.items():
            self.assertTrue(
                required_fields.issubset(entry.keys()),
                f"{name} missing fields: {required_fields - set(entry.keys())}",
            )
            pillars.add(entry["pillar"])
            if entry["backend"] == "adapter":
                adapters.add(name)

        self.assertEqual(
            pillars,
            {
                "stem_reasoning",
                "multimodal_vision",
                "world_knowledge",
                "multilingual",
                "instruction_following",
            },
        )
        self.assertEqual(
            adapters,
            {"mmlu_prox", "include_44", "kaleidoscope", "json_schema_bench"},
        )
        self.assertEqual(datasets["mm_ifeval"]["backend"], "vlmevalkit")

    def test_languages_yaml(self) -> None:
        cfg = load_yaml(REPO_ROOT / "configs" / "languages.yaml")
        self.assertEqual(
            cfg["fast_8_pack"]["languages"],
            ["es", "pt", "fr", "de", "pl", "hu", "el", "ar"],
        )
        self.assertEqual(cfg["fast_8_pack"]["non_latin_alt"], "ja")
        self.assertEqual(len(cfg["full_pack"]["eu_15"]), 15)
        self.assertEqual(cfg["full_pack"]["americas"], ["en", "es", "pt", "fr"])
        self.assertEqual(cfg["full_pack"]["anchors"], ["zh", "ja", "ko", "ar"])

    def test_fast_gate_suite(self) -> None:
        cfg = load_yaml(REPO_ROOT / "configs" / "suites" / "fast_gate.yaml")
        think_on = cfg["decoding_modes"]["think_on_xhigh"]
        self.assertAlmostEqual(think_on["temperature"], 1.0)
        self.assertAlmostEqual(think_on["top_p"], 0.95)
        self.assertEqual(think_on["top_k"], 20)
        self.assertAlmostEqual(think_on["min_p"], 0.0)
        self.assertAlmostEqual(think_on["presence_penalty"], 0.0)

        think_off = cfg["decoding_modes"]["think_off"]
        self.assertAlmostEqual(think_off["temperature"], 0.7)
        self.assertAlmostEqual(think_off["top_p"], 0.80)
        self.assertEqual(think_off["top_k"], 20)
        self.assertAlmostEqual(think_off["presence_penalty"], 1.5)

        self.assertEqual(cfg["benchmarks"]["global_mmlu"]["per_language_cap"], 150)
        self.assertEqual(cfg["benchmarks"]["aime25"]["avg_k"]["think_on"], 8)
        self.assertEqual(cfg["benchmarks"]["aime25"]["avg_k"]["think_off"], 4)
        self.assertEqual(cfg["benchmarks"]["gpqa_diamond"]["avg_k"]["think_on"], 4)
        self.assertIn("request_budget_cap", cfg)
        self.assertIn("token_budget_cap", cfg)

    def test_full_milestone_suite(self) -> None:
        cfg = load_yaml(REPO_ROOT / "configs" / "suites" / "full_milestone.yaml")
        valid_roles = {"full_only", "complement_holdout", "fast_overlap"}
        for name, entry in cfg["benchmarks"].items():
            self.assertIn(entry["holdout_role"], valid_roles, f"Invalid role on {name}")
        self.assertIs(
            cfg["benchmarks"]["json_schema_bench"]["disable_constrained_decoding"],
            True,
        )

    def test_recipes(self) -> None:
        cpt = load_yaml(REPO_ROOT / "configs" / "recipes" / "qwen38_cpt_pt.yaml")
        self.assertIs(cpt["format_guardrails"]["allow_think_tags"], False)
        self.assertIs(cpt["format_guardrails"]["allow_if_chat"], False)
        self.assertAlmostEqual(sum(cpt["general_guard_weights"].values()), 1.0)

        sft = load_yaml(REPO_ROOT / "configs" / "recipes" / "qwen38_sft_fusion.yaml")
        self.assertAlmostEqual(sft["q_on_target"], 0.70)
        self.assertEqual(sft["q_on_range"], [0.65, 0.75])
        self.assertAlmostEqual(sft["distill_tier_caps"]["tier3_max_share"], 0.30)
        self.assertAlmostEqual(sum(sft["pillar_weights"].values()), 1.0)
        by_id = {s["id"]: s for s in sft["sources"]}
        self.assertEqual(by_id["nemotron_v2_qwen"]["tier"], 2)
        self.assertEqual(by_id["nemotron_v2_qwen"]["generator_family"], "qwen")
        self.assertEqual(by_id["nemotron_v2_deepseek_r1"]["tier"], 3)
        self.assertEqual(by_id["nemotron_v2_deepseek_r1"]["generator_family"], "deepseek_r1")
        self.assertIs(by_id["instruction_hierarchy_v1"]["needs_teacher_generation"], True)

        rl = load_yaml(REPO_ROOT / "configs" / "recipes" / "qwen38_rl_opd.yaml")
        self.assertEqual(rl["thinking_to_non_thinking_ratio"], "4:1")
        self.assertAlmostEqual(rl["kl_beta"], 0.02)
        self.assertIs(rl["chord_sft_floor"], True)

        vert = load_yaml(REPO_ROOT / "configs" / "recipes" / "qwen38_vertical_ip_brand_sources.yaml")
        self.assertIs(vert["adds_eval_pillar"], False)
        self.assertIs(vert["deducts_general_quota"], False)
        self.assertIn("NEVER mix character identity", vert["supervision_boundary_guardrail"])
        v_by_id = {s["id"]: s for s in vert["sources"]}
        self.assertIs(v_by_id["logodet_3k"]["commercial_license_cleared"], False)


if __name__ == "__main__":
    unittest.main()
