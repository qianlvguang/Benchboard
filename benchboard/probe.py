"""vLLM endpoint probe and context budget guard using Python stdlib only."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable

from benchboard.anomalies import extract_reasoning_and_answer


def check_context_budget(
    input_text_tokens: int,
    history_tokens: int,
    image_tokens: int,
    max_tokens: int,
    max_model_len: int,
) -> tuple[bool, int]:
    """Check total context budget against max_model_len.

    Returns ``(fits, total_tokens)``.
    """
    total = input_text_tokens + history_tokens + image_tokens + max_tokens
    return (total <= max_model_len), total


def _open_url(
    req: urllib.request.Request,
    *,
    timeout: float,
    http_opener: Callable[..., Any] | None,
) -> tuple[int, str]:
    opener = http_opener if http_opener is not None else urllib.request.urlopen
    try:
        with opener(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            body = resp.read().decode("utf-8", errors="replace")
            return int(status), body
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="replace") if exc.fp else ""
        return int(exc.code), body


def _make_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def probe_endpoint(
    api_base: str,
    model: str,
    *,
    api_key: str = "",
    timeout: float = 30.0,
    requested_max_tokens: int = 32768,
    http_opener: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Probe an OpenAI-compatible vLLM endpoint for Benchboard readiness.

    Checks:
    - ``/v1/models`` for ``max_model_len``
    - ``enable_thinking=true`` and ``enable_thinking=false`` behavior
    - ``reasoning_effort="medium"`` support with graceful fallback
    """
    base = api_base.rstrip("/")
    headers = _make_headers(api_key)
    result: dict[str, Any] = {
        "api_base": base,
        "model": model,
        "max_model_len": None,
        "requested_max_tokens": requested_max_tokens,
        "budget_ok": False,
        "enable_thinking_true_ok": False,
        "enable_thinking_false_ok": False,
        "reasoning_parser_detected": None,
        "reasoning_effort_supported": False,
        "effective_mode": "unknown",
        "errors": [],
    }

    # 1. Query /v1/models for max_model_len.
    models_req = urllib.request.Request(f"{base}/v1/models", headers=headers, method="GET")
    try:
        status, body = _open_url(models_req, timeout=timeout, http_opener=http_opener)
        if 200 <= status < 300:
            data = json.loads(body)
            for item in data.get("data", []):
                if item.get("id") == model or result["max_model_len"] is None:
                    mml = item.get("max_model_len")
                    if isinstance(mml, int):
                        result["max_model_len"] = mml
                        if item.get("id") == model:
                            break
        else:
            result["errors"].append(f"/v1/models returned HTTP {status}")
    except Exception as exc:
        result["errors"].append(f"/v1/models error: {exc}")

    if isinstance(result["max_model_len"], int):
        ok, _ = check_context_budget(0, 0, 0, requested_max_tokens, result["max_model_len"])
        result["budget_ok"] = ok

    chat_url = f"{base}/v1/chat/completions"

    def _chat_probe(payload: dict[str, Any]) -> tuple[int, dict[str, Any] | None, str]:
        req = urllib.request.Request(
            chat_url,
            data=json.dumps(payload).encode("utf-8"),
            headers=headers,
            method="POST",
        )
        status, body = _open_url(req, timeout=timeout, http_opener=http_opener)
        if 200 <= status < 300:
            try:
                return status, json.loads(body), ""
            except json.JSONDecodeError as exc:
                return status, None, f"invalid JSON: {exc}"
        return status, None, body

    # 2. Test enable_thinking=true
    try:
        payload_on = {
            "model": model,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": True},
        }
        status, data, err = _chat_probe(payload_on)
        if 200 <= status < 300 and data and data.get("choices"):
            msg = data["choices"][0].get("message", {})
            parsed = extract_reasoning_and_answer(msg, thinking_enabled=True)
            result["enable_thinking_true_ok"] = True
            result["reasoning_parser_detected"] = parsed.parser_source
        else:
            result["errors"].append(f"enable_thinking=true failed (HTTP {status}): {err}")
    except Exception as exc:
        result["errors"].append(f"enable_thinking=true error: {exc}")

    # 3. Test enable_thinking=false
    try:
        payload_off = {
            "model": model,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 32,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        status, data, err = _chat_probe(payload_off)
        if 200 <= status < 300 and data and data.get("choices"):
            msg = data["choices"][0].get("message", {})
            parsed = extract_reasoning_and_answer(msg, thinking_enabled=False)
            result["enable_thinking_false_ok"] = not parsed.think_leak
            if parsed.think_leak:
                result["errors"].append("enable_thinking=false leaked non-empty reasoning")
        else:
            result["errors"].append(f"enable_thinking=false failed (HTTP {status}): {err}")
    except Exception as exc:
        result["errors"].append(f"enable_thinking=false error: {exc}")

    # 4. Test reasoning_effort="medium" with graceful fallback.
    try:
        payload_med = {
            "model": model,
            "messages": [{"role": "user", "content": "What is 2+2?"}],
            "max_tokens": 64,
            "chat_template_kwargs": {"enable_thinking": True},
            "reasoning_effort": "medium",
        }
        status, data, _ = _chat_probe(payload_med)
        if 200 <= status < 300 and data and data.get("choices"):
            result["reasoning_effort_supported"] = True
        else:
            result["reasoning_effort_supported"] = False
    except Exception:
        result["reasoning_effort_supported"] = False

    if result["enable_thinking_true_ok"] and result["enable_thinking_false_ok"]:
        result["effective_mode"] = (
            "dual_mode_with_effort" if result["reasoning_effort_supported"] else "dual_mode"
        )
    elif result["enable_thinking_true_ok"]:
        result["effective_mode"] = "think_on_only"
    elif result["enable_thinking_false_ok"]:
        result["effective_mode"] = "think_off_only"
    else:
        result["effective_mode"] = "unavailable"

    return result
