"""Vendor-agnostic LLM judge client, prompt builder, strict JSON parser, and Cohen's kappa."""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Callable, Sequence

VALID_LABELS = frozenset({"CORRECT", "INCORRECT", "NOT_ATTEMPTED"})

_SHORT_FACT_SYSTEM = (
    "You are a strict grading assistant. Compare the model's final answer against the gold answer "
    "for the given question.\n"
    "Classify the answer into exactly one label:\n"
    '- "CORRECT": The final answer fully matches the gold answer in fact/entity/number '
    "(minor wording, unit formatting, or alias differences are allowed).\n"
    '- "INCORRECT": The final answer makes a factual claim that contradicts, omits a required '
    "core part of, or differs from the gold answer.\n"
    '- "NOT_ATTEMPTED": The model explicitly declines to answer, states it does not know / lacks '
    "information, or gives an empty answer without guessing.\n\n"
    "Return ONLY valid JSON:\n"
    '{"label": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED", "reason": "<brief 1-sentence justification>"}'
)

_OPEN_SCIENCE_SYSTEM = (
    "You are a strict scientific grading assistant. Determine whether the model's final answer "
    "is mathematically or scientifically equivalent to the gold answer.\n"
    "Classify into exactly one label:\n"
    '- "CORRECT": Equivalent value, expression, unit conversion, or concise scientific claim.\n'
    '- "INCORRECT": Contradicts, omits required conditions, or differs from the gold answer.\n'
    '- "NOT_ATTEMPTED": Declines to answer or provides no substantive answer.\n\n'
    "Return ONLY valid JSON:\n"
    '{"label": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED", "reason": "<brief 1-sentence justification>"}'
)

_OCR_VQA_SYSTEM = (
    "You are a strict OCR/VQA grading assistant. Compare the model's final answer against the "
    "gold answer, allowing minor punctuation or casing differences.\n"
    "Classify into exactly one label:\n"
    '- "CORRECT": Accurately matches the gold text/value/Yes-No answer.\n'
    '- "INCORRECT": Wrong text/value/label or hallucinated content.\n'
    '- "NOT_ATTEMPTED": Declines to answer or gives an empty response.\n\n'
    "Return ONLY valid JSON:\n"
    '{"label": "CORRECT" | "INCORRECT" | "NOT_ATTEMPTED", "reason": "<brief 1-sentence justification>"}'
)

_PROTOCOL_SYSTEM_PROMPTS: dict[str, str] = {
    "short_fact_3way": _SHORT_FACT_SYSTEM,
    "open_science_equiv": _OPEN_SCIENCE_SYSTEM,
    "ocr_vqa_fallback": _OCR_VQA_SYSTEM,
}

_CODE_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class JudgeConfig:
    """Configuration for an OpenAI-compatible judge endpoint."""

    base_url: str
    api_key: str
    model: str
    temperature: float = 0.0
    concurrency: int = 8
    retries: int = 3
    timeout: float = 60.0

    @classmethod
    def from_env(cls) -> "JudgeConfig":
        """Load judge configuration from BENCHBOARD_JUDGE_* environment variables."""
        base_url = os.environ.get("BENCHBOARD_JUDGE_BASE_URL", "").strip()
        api_key = os.environ.get("BENCHBOARD_JUDGE_API_KEY", "").strip()
        model = os.environ.get("BENCHBOARD_JUDGE_MODEL", "").strip()
        concurrency = int(os.environ.get("BENCHBOARD_JUDGE_CONCURRENCY", "8"))
        retries = int(os.environ.get("BENCHBOARD_JUDGE_RETRIES", "3"))
        timeout = float(os.environ.get("BENCHBOARD_JUDGE_TIMEOUT", "60.0"))
        return cls(
            base_url=base_url,
            api_key=api_key,
            model=model,
            temperature=0.0,
            concurrency=concurrency,
            retries=retries,
            timeout=timeout,
        )


def build_judge_prompt(
    protocol: str,
    question: str,
    gold_answer: str,
    final_answer: str,
) -> tuple[str, str]:
    """Build ``(system_prompt, user_prompt)`` for the given grading protocol.

    Rejects raw ``<think>`` or ``</think>`` traces in ``final_answer``.
    """
    if protocol not in _PROTOCOL_SYSTEM_PROMPTS:
        valid = ", ".join(sorted(_PROTOCOL_SYSTEM_PROMPTS))
        raise ValueError(f"Unknown judge protocol {protocol!r}; expected one of: {valid}")
    if "<think>" in final_answer or "</think>" in final_answer:
        raise ValueError(
            "final_answer contains raw <think> trace; strip reasoning before grading"
        )
    system_prompt = _PROTOCOL_SYSTEM_PROMPTS[protocol]
    user_prompt = (
        f"Question:\n{question}\n\n"
        f"Gold Answer:\n{gold_answer}\n\n"
        f"Model Final Answer:\n{final_answer}"
    )
    return system_prompt, user_prompt


def parse_judge_verdict(raw_text: str) -> tuple[str | None, str]:
    """Strictly parse a judge JSON verdict.

    Returns ``(label, reason)`` where ``label`` is ``None`` on any parse or schema error
    so the caller maps it to ``E_judge``, never ``INCORRECT`` or ``NOT_ATTEMPTED``.
    """
    if not raw_text or not raw_text.strip():
        return None, "empty judge response"

    candidate = raw_text.strip()
    match = _CODE_FENCE_RE.match(candidate)
    if match:
        candidate = match.group(1).strip()

    try:
        payload = json.loads(candidate)
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"

    if not isinstance(payload, dict):
        return None, "judge JSON is not an object"

    label = payload.get("label")
    if not isinstance(label, str) or label not in VALID_LABELS:
        return None, f"invalid label: {label!r}"

    reason = payload.get("reason", "")
    return label, str(reason)


def grade_with_judge(
    config: JudgeConfig,
    protocol: str,
    question: str,
    gold_answer: str,
    final_answer: str,
    *,
    http_opener: Callable[..., Any] | None = None,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Call the judge endpoint with exponential backoff and return a verdict dict."""
    system_prompt, user_prompt = build_judge_prompt(
        protocol, question, gold_answer, final_answer
    )
    url = f"{config.base_url.rstrip('/')}/v1/chat/completions"
    headers = {"Content-Type": "application/json"}
    if config.api_key:
        headers["Authorization"] = f"Bearer {config.api_key}"
    body = json.dumps(
        {
            "model": config.model,
            "temperature": config.temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
    ).encode("utf-8")

    opener = http_opener if http_opener is not None else urllib.request.urlopen
    last_error = ""

    for attempt in range(max(1, config.retries)):
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with opener(req, timeout=config.timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            content = data["choices"][0]["message"]["content"]
            label, reason = parse_judge_verdict(content)
            return {
                "label": label,
                "reason": reason,
                "is_judge_error": label is None,
                "judge_model_id": data.get("model", config.model),
                "attempts": attempt + 1,
            }
        except (urllib.error.HTTPError, urllib.error.URLError, json.JSONDecodeError, KeyError, IndexError) as exc:
            last_error = str(exc)
            if attempt + 1 < config.retries:
                sleep_fn(min(2.0 ** attempt, 8.0))

    return {
        "label": None,
        "reason": f"judge request failed: {last_error}",
        "is_judge_error": True,
        "judge_model_id": config.model,
        "attempts": max(1, config.retries),
    }


def cohen_kappa(labels_a: Sequence[str], labels_b: Sequence[str]) -> float:
    """Compute Cohen's kappa agreement between two equal-length label sequences."""
    if len(labels_a) != len(labels_b):
        raise ValueError(
            f"Label sequences must have equal length, got {len(labels_a)} and {len(labels_b)}"
        )
    n = len(labels_a)
    if n == 0:
        return 0.0

    agree = sum(1 for a, b in zip(labels_a, labels_b) if a == b)
    p_o = agree / n

    categories = set(labels_a) | set(labels_b)
    p_e = 0.0
    for cat in categories:
        count_a = sum(1 for a in labels_a if a == cat)
        count_b = sum(1 for b in labels_b if b == cat)
        p_e += (count_a / n) * (count_b / n)

    if p_e == 1.0:
        return 1.0
    return (p_o - p_e) / (1.0 - p_e)
