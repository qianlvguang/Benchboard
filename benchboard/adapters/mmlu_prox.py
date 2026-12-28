"""MMLU-ProX (29 languages, 10-way MCQ) lightweight adapter."""

from __future__ import annotations

import re
from typing import Any

from benchboard.adapters.base import BaseAdapter


LETTERS_10 = "ABCDEFGHIJ"
_ANSWER_RE = re.compile(r"\b([A-J])\b")


def _extract_choice_letter(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    if stripped.upper() in LETTERS_10 and len(stripped) == 1:
        return stripped.upper()
    m = re.search(r"(?:answer|选项|答案)\s*(?:is|:|：)?\s*\(?([A-J])\)?", stripped, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    matches = _ANSWER_RE.findall(stripped)
    return matches[-1].upper() if matches else None


class MMLUProXAdapter(BaseAdapter):
    benchmark = "mmlu_prox"
    hf_repo = "li-lab/MMLU-ProX"
    pillar = "multilingual_eu_americas"

    def normalize_records(self, records: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        language = kwargs.get("language")
        out: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            options = list(rec.get("options") or rec.get("choices") or [])
            sid = str(rec.get("sample_id") or rec.get("question_id") or rec.get("id") or idx)
            out.append(
                {
                    "sample_id": sid,
                    "group_id": str(rec.get("group_id") or sid),
                    "language": str(rec.get("language") or language or "en"),
                    "subject": str(rec.get("category") or rec.get("subject") or ""),
                    "question": str(rec.get("question") or ""),
                    "options": options,
                    "gold_answer": str(rec.get("answer") or rec.get("gold_answer") or "").strip().upper(),
                }
            )
        return out

    def score_record(self, record: dict[str, Any], final_answer: str) -> dict[str, Any]:
        pred = _extract_choice_letter(final_answer)
        gold = str(record.get("gold_answer") or "").strip().upper()
        correct = pred is not None and pred == gold
        return {
            "sample_id": record.get("sample_id"),
            "pred": pred,
            "gold": gold,
            "correct": correct,
            "label": "CORRECT" if correct else "INCORRECT",
        }
