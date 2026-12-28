"""INCLUDE (44 languages, native regional exam questions) lightweight adapter."""

from __future__ import annotations

import re
from typing import Any

from benchboard.adapters.base import BaseAdapter


LETTERS = "ABCDEFGH"
_ANSWER_RE = re.compile(r"\b([A-H])\b")


def _extract_letter(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    if len(stripped) == 1 and stripped.upper() in LETTERS:
        return stripped.upper()
    m = re.search(r"(?:answer|选项|答案)\s*(?:is|:|：)?\s*\(?([A-H])\)?", stripped, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    matches = _ANSWER_RE.findall(stripped)
    return matches[-1].upper() if matches else None


class Include44Adapter(BaseAdapter):
    benchmark = "include_44"
    hf_repo = "CohereLabs/include-base-44"
    pillar = "multilingual_eu_americas"

    def normalize_records(self, records: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        language = kwargs.get("language")
        out: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            options = rec.get("options") or [
                rec.get(k) for k in ("option_a", "option_b", "option_c", "option_d") if rec.get(k) is not None
            ]
            raw_ans = rec.get("answer")
            if isinstance(raw_ans, int) and 0 <= raw_ans < len(LETTERS):
                gold = LETTERS[raw_ans]
            else:
                gold = str(raw_ans if raw_ans is not None else rec.get("gold_answer") or "").strip().upper()
            sid = str(rec.get("sample_id") or rec.get("id") or idx)
            out.append(
                {
                    "sample_id": sid,
                    "group_id": str(rec.get("group_id") or sid),
                    "language": str(rec.get("language") or language or "en"),
                    "subject": str(rec.get("subject") or rec.get("domain") or ""),
                    "question": str(rec.get("question") or ""),
                    "options": [str(o) for o in options],
                    "gold_answer": gold,
                }
            )
        return out

    def score_record(self, record: dict[str, Any], final_answer: str) -> dict[str, Any]:
        pred = _extract_letter(final_answer)
        gold = str(record.get("gold_answer") or "").strip().upper()
        correct = pred is not None and pred == gold
        return {
            "sample_id": record.get("sample_id"),
            "pred": pred,
            "gold": gold,
            "correct": correct,
            "label": "CORRECT" if correct else "INCORRECT",
        }
