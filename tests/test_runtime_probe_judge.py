"""Offline unit tests for vision, anomalies, probe, and judge modules."""

from __future__ import annotations

import json
import os
import unittest
import urllib.error
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import patch

from benchboard.anomalies import (
    ParsedResponse,
    analyze_response,
    detect_repetition_loop,
    extract_reasoning_and_answer,
)
from benchboard.judge import (
    JudgeConfig,
    build_judge_prompt,
    cohen_kappa,
    grade_with_judge,
    parse_judge_verdict,
)
from benchboard.probe import check_context_budget, probe_endpoint
from benchboard.vision import (
    QWEN38_GRID,
    QWEN38_MERGE_SIZE,
    QWEN38_PATCH_SIZE,
    VISION_TIERS,
    compute_qwen38_grid_size,
    estimate_image_tokens,
    resize_image_to_base64,
)


class _FakeHTTPResponse:
    def __init__(self, payload: dict | str, status: int = 200) -> None:
        self._body = (
            json.dumps(payload).encode("utf-8")
            if isinstance(payload, dict)
            else payload.encode("utf-8")
        )
        self.status = status

    def read(self) -> bytes:
        return self._body

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, *args: object) -> None:
        return None


class TestVision(unittest.TestCase):
    def test_constants(self) -> None:
        self.assertEqual(QWEN38_PATCH_SIZE, 16)
        self.assertEqual(QWEN38_MERGE_SIZE, 2)
        self.assertEqual(QWEN38_GRID, 32)
        self.assertEqual(VISION_TIERS["regular"]["max_tokens"], 1764)
        self.assertEqual(VISION_TIERS["high_res"]["max_tokens"], 4096)

    def test_exact_tier_sizes(self) -> None:
        self.assertEqual(
            compute_qwen38_grid_size(1344, 1344, VISION_TIERS["regular"]["max_pixels"]),
            (1344, 1344, 1764),
        )
        self.assertEqual(
            compute_qwen38_grid_size(2048, 2048, VISION_TIERS["high_res"]["max_pixels"]),
            (2048, 2048, 4096),
        )

    def test_downscale_respects_max_pixels_and_grid(self) -> None:
        w, h, tokens = compute_qwen38_grid_size(
            4096, 2048, VISION_TIERS["regular"]["max_pixels"]
        )
        self.assertEqual(w % 32, 0)
        self.assertEqual(h % 32, 0)
        self.assertLessEqual(w * h, VISION_TIERS["regular"]["max_pixels"])
        self.assertEqual(tokens, (w // 32) * (h // 32))

    def test_estimate_image_tokens(self) -> None:
        self.assertEqual(estimate_image_tokens(1344, 1344, tier="regular"), 1764)
        self.assertEqual(estimate_image_tokens(2048, 2048, tier="high_res"), 4096)
        with self.assertRaises(ValueError):
            estimate_image_tokens(100, 100, tier="invalid")

    def test_resize_without_pillow_raises_clean_import_error(self) -> None:
        with patch.dict("sys.modules", {"PIL": None, "PIL.Image": None}):
            with self.assertRaises(ImportError) as ctx:
                resize_image_to_base64("dummy.png")
            self.assertIn("Pillow", str(ctx.exception))


class TestAnomalies(unittest.TestCase):
    def test_extract_reasoning_field(self) -> None:
        msg = SimpleNamespace(reasoning="step 1 -> 2", content="42")
        parsed = extract_reasoning_and_answer(msg, thinking_enabled=True)
        self.assertIsInstance(parsed, ParsedResponse)
        self.assertEqual(parsed.parser_source, "reasoning")
        self.assertEqual(parsed.reasoning, "step 1 -> 2")
        self.assertEqual(parsed.final_answer, "42")
        self.assertFalse(parsed.think_unclosed)
        self.assertFalse(parsed.think_leak)

    def test_extract_reasoning_content_field(self) -> None:
        msg = {"reasoning_content": "checking...", "content": "Paris"}
        parsed = extract_reasoning_and_answer(msg, thinking_enabled=True)
        self.assertEqual(parsed.parser_source, "reasoning_content")
        self.assertEqual(parsed.reasoning, "checking...")
        self.assertEqual(parsed.final_answer, "Paris")

    def test_extract_inline_think_and_bare_close(self) -> None:
        msg_inline = {"content": "<think>let me calculate</think>\n4"}
        p1 = extract_reasoning_and_answer(msg_inline, thinking_enabled=True)
        self.assertEqual(p1.parser_source, "inline_think")
        self.assertEqual(p1.reasoning, "let me calculate")
        self.assertEqual(p1.final_answer, "4")

        msg_bare = {"content": "let me calculate</think>\n4"}
        p2 = extract_reasoning_and_answer(msg_bare, thinking_enabled=True)
        self.assertEqual(p2.parser_source, "inline_bare_close")
        self.assertEqual(p2.reasoning, "let me calculate")
        self.assertEqual(p2.final_answer, "4")

    def test_think_off_empty_tag_is_not_leak(self) -> None:
        msg = {"content": "<think>\n\n</think>\nHello"}
        parsed = extract_reasoning_and_answer(msg, thinking_enabled=False)
        self.assertFalse(parsed.think_leak)
        self.assertEqual(parsed.final_answer, "Hello")

    def test_think_off_nonempty_reasoning_is_leak(self) -> None:
        msg = {"content": "<think>oops secret chain</think>\nHello"}
        parsed = extract_reasoning_and_answer(msg, thinking_enabled=False)
        self.assertTrue(parsed.think_leak)

    def test_unclosed_think_truncation(self) -> None:
        msg = {"content": "<think>still thinking without end"}
        parsed = extract_reasoning_and_answer(
            msg, thinking_enabled=True, finish_reason="length"
        )
        self.assertTrue(parsed.think_unclosed)
        self.assertEqual(parsed.parser_source, "inline_think_unclosed")

    def test_detect_repetition_loop(self) -> None:
        phrase = "the quick brown fox jumps over lazy dog "
        self.assertTrue(detect_repetition_loop(phrase * 5, ngram_size=8, min_repeats=4))
        self.assertFalse(
            detect_repetition_loop("A normal concise answer to the question.", ngram_size=8, min_repeats=4)
        )

    def test_analyze_response_all_probes(self) -> None:
        res_err = analyze_response(None, thinking_enabled=True, api_error="timeout")
        self.assertTrue(res_err["empty_or_error"])
        self.assertFalse(res_err["think_unclosed_truncation"])

        res_ok = analyze_response(
            {"content": "<think>ok</think>Final answer"}, thinking_enabled=True
        )
        self.assertFalse(res_ok["empty_or_error"])
        self.assertFalse(res_ok["think_unclosed_truncation"])
        self.assertFalse(res_ok["think_leak"])
        self.assertFalse(res_ok["repetition_loop"])


class TestProbe(unittest.TestCase):
    def test_check_context_budget(self) -> None:
        ok, total = check_context_budget(1000, 500, 1764, 32768, 65536)
        self.assertTrue(ok)
        self.assertEqual(total, 36032)

        ok2, total2 = check_context_budget(1000, 500, 4096, 16384, 16384)
        self.assertFalse(ok2)
        self.assertEqual(total2, 21980)

    def test_probe_endpoint_fallback_on_reasoning_effort_400(self) -> None:
        def mock_opener(req, timeout=30.0):
            url = req.full_url
            if url.endswith("/v1/models"):
                return _FakeHTTPResponse({"data": [{"id": "qwen3.8", "max_model_len": 65536}]})
            payload = json.loads(req.data.decode("utf-8"))
            if "reasoning_effort" in payload:
                raise urllib.error.HTTPError(
                    url, 400, "Bad Request", {}, BytesIO(b"unsupported reasoning_effort")
                )
            if payload.get("chat_template_kwargs", {}).get("enable_thinking"):
                return _FakeHTTPResponse(
                    {"choices": [{"message": {"reasoning": "2+2=4", "content": "4"}}]}
                )
            return _FakeHTTPResponse(
                {"choices": [{"message": {"content": "<think>\n\n</think>\n4"}}]}
            )

        info = probe_endpoint(
            "http://localhost:8000",
            "qwen3.8",
            requested_max_tokens=32768,
            http_opener=mock_opener,
        )
        self.assertEqual(info["max_model_len"], 65536)
        self.assertTrue(info["budget_ok"])
        self.assertTrue(info["enable_thinking_true_ok"])
        self.assertTrue(info["enable_thinking_false_ok"])
        self.assertEqual(info["reasoning_parser_detected"], "reasoning")
        self.assertFalse(info["reasoning_effort_supported"])
        self.assertEqual(info["effective_mode"], "dual_mode")


class TestJudge(unittest.TestCase):
    def test_judge_config_from_env(self) -> None:
        env = {
            "BENCHBOARD_JUDGE_BASE_URL": "https://judge.example.com",
            "BENCHBOARD_JUDGE_API_KEY": "sk-test",
            "BENCHBOARD_JUDGE_MODEL": "judge-model-v1",
            "BENCHBOARD_JUDGE_CONCURRENCY": "4",
            "BENCHBOARD_JUDGE_RETRIES": "2",
        }
        with patch.dict(os.environ, env, clear=False):
            cfg = JudgeConfig.from_env()
        self.assertEqual(cfg.base_url, "https://judge.example.com")
        self.assertEqual(cfg.api_key, "sk-test")
        self.assertEqual(cfg.model, "judge-model-v1")
        self.assertEqual(cfg.temperature, 0.0)
        self.assertEqual(cfg.concurrency, 4)
        self.assertEqual(cfg.retries, 2)

    def test_build_judge_prompt_protocols_and_think_rejection(self) -> None:
        for proto in ("short_fact_3way", "open_science_equiv", "ocr_vqa_fallback"):
            sys_p, usr_p = build_judge_prompt(proto, "Q?", "42", "42")
            self.assertIn("CORRECT", sys_p)
            self.assertIn("42", usr_p)

        with self.assertRaises(ValueError):
            build_judge_prompt("short_fact_3way", "Q?", "42", "<think>raw</think>42")

        with self.assertRaises(ValueError):
            build_judge_prompt("unknown_proto", "Q?", "42", "42")

    def test_parse_judge_verdict_strict(self) -> None:
        self.assertEqual(
            parse_judge_verdict('{"label": "CORRECT", "reason": "exact match"}'),
            ("CORRECT", "exact match"),
        )
        self.assertEqual(
            parse_judge_verdict('```json\n{"label": "NOT_ATTEMPTED", "reason": "declined"}\n```'),
            ("NOT_ATTEMPTED", "declined"),
        )
        label, _ = parse_judge_verdict("not json at all")
        self.assertIsNone(label)
        label2, _ = parse_judge_verdict('{"label": "MAYBE", "reason": "unsure"}')
        self.assertIsNone(label2)

    def test_grade_with_judge_retry_and_parse_error(self) -> None:
        cfg = JudgeConfig(base_url="http://judge.local", api_key="", model="j1", retries=2)
        calls = {"n": 0}

        def mock_opener(req, timeout=60.0):
            calls["n"] += 1
            if calls["n"] == 1:
                raise urllib.error.HTTPError(
                    req.full_url, 500, "Server Error", {}, BytesIO(b"err")
                )
            return _FakeHTTPResponse(
                {
                    "model": "j1-actual",
                    "choices": [{"message": {"content": '{"label": "CORRECT", "reason": "ok"}'}}],
                }
            )

        slept: list[float] = []
        verdict = grade_with_judge(
            cfg,
            "short_fact_3way",
            "Capital of France?",
            "Paris",
            "Paris",
            http_opener=mock_opener,
            sleep_fn=slept.append,
        )
        self.assertEqual(verdict["label"], "CORRECT")
        self.assertFalse(verdict["is_judge_error"])
        self.assertEqual(verdict["attempts"], 2)
        self.assertEqual(slept, [1.0])

    def test_cohen_kappa(self) -> None:
        self.assertAlmostEqual(
            cohen_kappa(["C", "I", "N", "C"], ["C", "I", "N", "C"]), 1.0
        )
        k = cohen_kappa(["C", "C", "I", "I"], ["C", "I", "I", "I"])
        self.assertGreater(k, 0.0)
        self.assertLess(k, 1.0)


if __name__ == "__main__":
    unittest.main()
