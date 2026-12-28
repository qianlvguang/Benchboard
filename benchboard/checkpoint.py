"""Conflict-free composite resume keys and append-only JSONL ledger."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

from benchboard.io_utils import append_jsonl, read_jsonl


@dataclass(frozen=True)
class ResumeKey:
    """7-tuple composite key preventing collisions across repeats, turns, and variants.

    Covers:
    - AIME avg@8 (repeat_idx 0..7)
    - Multi-IF 3 turns (turn_idx 0..2 or 1..3)
    - MMMU-Pro Standard vs Vision-Only (variant)
    - HRBench 4K vs 8K (variant)
    - Think On vs Think Off (mode)
    """

    run_id: str
    benchmark: str
    variant: str
    mode: str
    sample_id: str
    repeat_idx: int = 0
    turn_idx: int = 0

    def __post_init__(self) -> None:
        if not self.run_id:
            raise ValueError("ResumeKey.run_id must be non-empty")
        if not self.benchmark:
            raise ValueError("ResumeKey.benchmark must be non-empty")
        if not self.mode:
            raise ValueError("ResumeKey.mode must be non-empty")
        if not self.sample_id:
            raise ValueError("ResumeKey.sample_id must be non-empty")
        if self.repeat_idx < 0:
            raise ValueError("ResumeKey.repeat_idx must be >= 0")
        if self.turn_idx < 0:
            raise ValueError("ResumeKey.turn_idx must be >= 0")

    def as_tuple(self) -> tuple[str, str, str, str, str, int, int]:
        return (
            self.run_id,
            self.benchmark,
            self.variant,
            self.mode,
            self.sample_id,
            int(self.repeat_idx),
            int(self.turn_idx),
        )

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_record(cls, record: dict[str, Any]) -> "ResumeKey":
        return cls(
            run_id=str(record["run_id"]),
            benchmark=str(record["benchmark"]),
            variant=str(record.get("variant", "default")),
            mode=str(record["mode"]),
            sample_id=str(record["sample_id"]),
            repeat_idx=int(record.get("repeat_idx", 0)),
            turn_idx=int(record.get("turn_idx", 0)),
        )


class CheckpointLedger:
    """Append-only JSONL ledger with deduplicated resume lookup."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records: dict[tuple[str, str, str, str, str, int, int], dict[str, Any]] = {}
        if self.path.exists():
            self.load()

    def load(self) -> dict[tuple[str, str, str, str, str, int, int], dict[str, Any]]:
        """Reload the ledger, keeping the latest record for any duplicate ResumeKey."""
        self._records.clear()
        for row in read_jsonl(self.path):
            key = ResumeKey.from_record(row).as_tuple()
            self._records[key] = row
        return dict(self._records)

    def append(self, key: ResumeKey, payload: dict[str, Any]) -> dict[str, Any]:
        """Append a single record to the JSONL ledger and update in-memory index."""
        record = {**payload, **key.as_dict()}
        append_jsonl(self.path, record)
        self._records[key.as_tuple()] = record
        return record

    def has(self, key: ResumeKey) -> bool:
        return key.as_tuple() in self._records

    def get(self, key: ResumeKey) -> dict[str, Any] | None:
        return self._records.get(key.as_tuple())

    def completed_keys(self) -> set[tuple[str, str, str, str, str, int, int]]:
        return set(self._records.keys())

    def deduplicated_records(self) -> list[dict[str, Any]]:
        return list(self._records.values())

    def filter_pending(self, keys: Iterable[ResumeKey]) -> list[ResumeKey]:
        return [k for k in keys if k.as_tuple() not in self._records]

    def __len__(self) -> int:
        return len(self._records)


def load_resume_index(path: str | Path) -> dict[tuple[str, str, str, str, str, int, int], dict[str, Any]]:
    """Convenience helper returning the deduplicated ResumeKey -> record mapping."""
    ledger = CheckpointLedger(path)
    return ledger.load() if ledger.path.exists() else {}
