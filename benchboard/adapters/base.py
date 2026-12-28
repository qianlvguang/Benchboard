"""Base class for lightweight Benchboard dataset adapters."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any


class BaseAdapter(ABC):
    """Minimal contract shared by custom HF dataset adapters."""

    benchmark: str = ""
    hf_repo: str = ""
    pillar: str = ""

    @abstractmethod
    def normalize_records(self, records: list[dict[str, Any]], **kwargs: Any) -> list[dict[str, Any]]:
        """Normalize raw HF records into Benchboard's canonical record schema."""

    @abstractmethod
    def score_record(self, record: dict[str, Any], final_answer: str) -> dict[str, Any]:
        """Score a model's post-`</think>` final answer against a normalized record."""
