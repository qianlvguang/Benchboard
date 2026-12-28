"""Kaleidoscope (18 languages, native multimodal exams) lightweight adapter.

Enforces the 3-layer non-coding filter including image-OCR checks so items like
mislabelled math questions containing ANSI C code screenshots are excluded.
"""

from __future__ import annotations

import re
from typing import Any

from benchboard.adapters.base import BaseAdapter
from benchboard.subsets import filter_non_coding_items


LETTERS = "ABCDEFGHIJ"
_ANSWER_RE = re.compile(r"\b([A-J])\b")


def _extract_letter(text: str) -> str | None:
    if not text:
        return None
    stripped = text.strip()
    if len(stripped) == 1 and stripped.upper() in LETTERS:
        return stripped.upper()
    m = re.search(r"(?:answer|选项|答案)\s*(?:is|:|：)?\s*\(?([A-J])\)?", stripped, re.IGNORECASE)
    if m:
        return m.group(1).upper()
    matches = _ANSWER_RE.findall(stripped)
    return matches[-1].upper() if matches else None


class KaleidoscopeAdapter(BaseAdapter):
    benchmark = "kaleidoscope"
    hf_repo = "CohereLabs/kaleidoscope"
    pillar = "multilingual_eu_americas"

    def normalize_records(
        self,
        records: list[dict[str, Any]],
        *,
        manual_excluded_ids: set[str] | list[str] | None = None,
        return_excluded: bool = False,
        **kwargs: Any,
    ) -> list[dict[str, Any]] | tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        language = kwargs.get("language")
        prepared: list[dict[str, Any]] = []
        for idx, rec in enumerate(records):
            sid = str(rec.get("sample_id") or rec.get("id") or idx)
            prepared.append(
                {
                    "sample_id": sid,
                    "group_id": str(rec.get("group_id") or sid),
                    "language": str(rec.get("language") or language or "en"),
                    "subject": str(rec.get("subject") or rec.get("category") or ""),
                    "question": str(rec.get("question") or ""),
                    "options": [str(o) for o in (rec.get("options") or [])],
                    "image": rec.get("image") or rec.get("image_path"),
                    "ocr_text": str(rec.get("ocr_text") or rec.get("image_ocr") or ""),
                    "gold_answer": str(rec.get("answer") or rec.get("gold_answer") or "").strip().upper(),
                }
            )

        kept, excluded = filter_non_coding_items(prepared, manual_excluded_ids=manual_excluded_ids)
        if return_excluded:
            return kept, excluded
        return kept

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
