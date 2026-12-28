"""Three-shape <think> extraction and Qwen3.8-specific anomaly probes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

THINK_OPEN = "<think>"
THINK_CLOSE = "</think>"


@dataclass(frozen=True)
class ParsedResponse:
    """Normalized representation of a model response after <think> stripping."""

    reasoning: str
    final_answer: str
    parser_source: str
    think_unclosed: bool
    think_leak: bool


def _get_field(message: Any, name: str) -> str | None:
    if message is None:
        return None
    if isinstance(message, dict):
        val = message.get(name)
    else:
        val = getattr(message, name, None)
    if val is None:
        return None
    return str(val)


def extract_reasoning_and_answer(
    message: Any,
    *,
    thinking_enabled: bool,
    finish_reason: str | None = None,
) -> ParsedResponse:
    """Extract reasoning and final answer across all 3 vLLM v0.32.0 response shapes.

    Supported shapes:
    1. ``message.reasoning``
    2. ``message.reasoning_content``
    3. Inline ``message.content`` with ``<think>...</think>final`` OR bare closing
       ``...thinking...</think>final``.
    """
    content = _get_field(message, "content") or ""
    reasoning_field = _get_field(message, "reasoning")
    reasoning_content_field = _get_field(message, "reasoning_content")

    parser_source = "content_only"
    reasoning = ""
    final_answer = content
    think_unclosed = False

    if reasoning_field is not None:
        parser_source = "reasoning"
        reasoning = reasoning_field
        final_answer = content.strip()
        if thinking_enabled and finish_reason == "length" and not final_answer:
            think_unclosed = True
    elif reasoning_content_field is not None:
        parser_source = "reasoning_content"
        reasoning = reasoning_content_field
        final_answer = content.strip()
        if thinking_enabled and finish_reason == "length" and not final_answer:
            think_unclosed = True
    elif THINK_CLOSE in content:
        close_idx = content.rfind(THINK_CLOSE)
        prefix = content[:close_idx]
        after = content[close_idx + len(THINK_CLOSE) :]
        if THINK_OPEN in prefix:
            open_idx = prefix.find(THINK_OPEN)
            reasoning = prefix[open_idx + len(THINK_OPEN) :]
            parser_source = "inline_think"
        else:
            reasoning = prefix
            parser_source = "inline_bare_close"
        final_answer = after.strip()
    elif THINK_OPEN in content:
        open_idx = content.find(THINK_OPEN)
        reasoning = content[open_idx + len(THINK_OPEN) :]
        final_answer = content[:open_idx].strip()
        parser_source = "inline_think_unclosed"
        think_unclosed = True
    else:
        final_answer = content.strip()

    think_leak = (not thinking_enabled) and bool(reasoning.strip())
    if not thinking_enabled and think_unclosed:
        think_leak = True

    return ParsedResponse(
        reasoning=reasoning.strip(),
        final_answer=final_answer,
        parser_source=parser_source,
        think_unclosed=think_unclosed,
        think_leak=think_leak,
    )


def detect_repetition_loop(
    text: str,
    ngram_size: int = 8,
    min_repeats: int = 4,
) -> bool:
    """Detect consecutive repeating n-grams in model output."""
    if not text or ngram_size <= 0 or min_repeats < 2:
        return False

    tokens = text.split()
    if len(tokens) >= ngram_size * min_repeats:
        seen: dict[tuple[str, ...], int] = {}
        for i in range(len(tokens) - ngram_size + 1):
            ng = tuple(tokens[i : i + ngram_size])
            count = seen.get(ng, 0) + 1
            if count >= min_repeats:
                return True
            seen[ng] = count

    # Character-level fallback for unspaced scripts (e.g. Chinese/Japanese) or long repeated phrases.
    if len(text) >= ngram_size * min_repeats:
        char_seen: dict[str, int] = {}
        for i in range(0, len(text) - ngram_size + 1):
            ng = text[i : i + ngram_size]
            if not ng.strip():
                continue
            count = char_seen.get(ng, 0) + 1
            if count >= min_repeats:
                # Require consecutive repeats to avoid false positives on common substrings.
                if (ng * min_repeats) in text or text.count(ng) >= min_repeats * 2:
                    return True
            char_seen[ng] = count

    return False


def analyze_response(
    message: Any,
    *,
    thinking_enabled: bool,
    finish_reason: str | None = None,
    api_error: str | None = None,
) -> dict[str, Any]:
    """Run all 4 Qwen3.8 anomaly probes on a single response."""
    if api_error is not None:
        parsed = ParsedResponse(
            reasoning="",
            final_answer="",
            parser_source="api_error",
            think_unclosed=False,
            think_leak=False,
        )
        return {
            "empty_or_error": True,
            "think_unclosed_truncation": False,
            "think_leak": False,
            "repetition_loop": False,
            "api_error": api_error,
            "parsed": parsed,
        }

    parsed = extract_reasoning_and_answer(
        message,
        thinking_enabled=thinking_enabled,
        finish_reason=finish_reason,
    )
    empty_or_error = not bool(parsed.final_answer.strip()) and not parsed.think_unclosed
    raw_text = f"{parsed.reasoning}\n{parsed.final_answer}".strip()
    rep_loop = detect_repetition_loop(raw_text)

    return {
        "empty_or_error": empty_or_error,
        "think_unclosed_truncation": parsed.think_unclosed,
        "think_leak": parsed.think_leak,
        "repetition_loop": rep_loop,
        "api_error": None,
        "parsed": parsed,
    }
