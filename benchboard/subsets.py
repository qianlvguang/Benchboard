"""Deterministic stratified subsetting, 3-layer non-coding filter, and holdout manifests."""

from __future__ import annotations

import random
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from benchboard.io_utils import dump_json, sha256_text


LAYER1_EXCLUDED_CATEGORIES = (
    "computer science",
    "computer_science",
    "programming",
    "software engineering",
    "software_engineering",
    "coding",
    "code",
    "sql",
    "database",
    "databases",
    "cybersecurity",
    "computer security",
    "tool calling",
    "tool_calling",
    "function calling",
    "function_calling",
    "mcp",
    "agent",
    "agents",
    "swe",
    "repository",
    "debugging",
)

LAYER2_CODE_TOOL_RE = re.compile(
    r"("
    r"```|"
    r"\b#include\s*<[^>]+>|"
    r"\bint\s+main\s*\(|"
    r"\bdef\s+[A-Za-z_]\w*\s*\(|"
    r"\bclass\s+[A-Za-z_]\w*\s*[:({]|"
    r"\bfunction\s+[A-Za-z_]\w*\s*\(|"
    r"\bconsole\.log\s*\(|"
    r"\bSystem\.out\.println\s*\(|"
    r"\bprintf\s*\(|"
    r"\bSELECT\s+.+\s+FROM\s+|"
    r"\bINSERT\s+INTO\s+|"
    r"\bUPDATE\s+\w+\s+SET\s+|"
    r"\bDELETE\s+FROM\s+|"
    r"\bfunction_call\b|\btool_call\b|\btool_calls\b|\bMCP\b|"
    r"\bANSI\s+C\b|"
    r"\bPython\s+code\b|\bsource\s+code\b|\bdebug\s+the\s+code\b|\bcode\s+snippet\b"
    r")",
    re.IGNORECASE | re.DOTALL,
)

LAYER3_OCR_CODE_RE = re.compile(
    r"("
    r"#include\s*<|"
    r"\bint\s+main\s*\(|"
    r"\bprintf\s*\(|"
    r"\bscanf\s*\(|"
    r"\bdef\s+[A-Za-z_]\w*\s*\(|"
    r"\bimport\s+(?:os|sys|json|re|numpy|pandas|torch)\b|"
    r"\bconsole\.log\s*\(|"
    r"\bSELECT\s+.+\s+FROM\s+|"
    r"\breturn\s+0\s*;|"
    r"\bstd::cout\b|"
    r"\bpublic\s+static\s+void\s+main\b|"
    r"\bANSI\s+C\b"
    r")",
    re.IGNORECASE | re.DOTALL,
)


def _record_id(record: dict[str, Any]) -> str:
    return str(record.get("sample_id") or record.get("id") or "")


def _group_id(record: dict[str, Any]) -> str | None:
    gid = record.get("group_id")
    if gid is None or str(gid).strip() == "":
        return None
    return str(gid)


def _layer1_hit(record: dict[str, Any]) -> bool:
    for field in ("subject", "category", "sub_category", "discipline", "domain"):
        val = record.get(field)
        if not val:
            continue
        text = str(val).strip().lower()
        for banned in LAYER1_EXCLUDED_CATEGORIES:
            if text == banned or re.search(rf"\b{re.escape(banned)}\b", text):
                return True
    return False


def _layer2_hit(record: dict[str, Any]) -> bool:
    parts: list[str] = []
    for field in ("question", "prompt", "text", "context"):
        val = record.get(field)
        if isinstance(val, str) and val:
            parts.append(val)
    options = record.get("options") or record.get("choices")
    if isinstance(options, list):
        parts.extend(str(o) for o in options)
    elif isinstance(options, dict):
        parts.extend(str(v) for v in options.values())
    if not parts:
        return False
    return bool(LAYER2_CODE_TOOL_RE.search("\n".join(parts)))


def _layer3_ocr_hit(record: dict[str, Any]) -> bool:
    for field in ("ocr_text", "image_ocr", "image_text"):
        val = record.get(field)
        if isinstance(val, str) and val and LAYER3_OCR_CODE_RE.search(val):
            return True
    return False


def filter_non_coding_items(
    records: list[dict[str, Any]],
    *,
    manual_excluded_ids: set[str] | list[str] | tuple[str, ...] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Apply the universal 3-layer non-coding / non-tool filter with `group_id` propagation.

    Layers:
    1. Metadata subject/category/discipline exclusion.
    2. Question/option text regex for code snippets, SQL, and tool/function calls.
    3. Image-OCR text regex + manual exclusion IDs.
    If any item in a `group_id` is excluded, all other items sharing that `group_id`
    are also excluded.
    """
    manual_set = {str(x) for x in (manual_excluded_ids or ())}
    direct_reasons: dict[str, list[str]] = {}
    excluded_groups: set[str] = set()

    for rec in records:
        sid = _record_id(rec)
        reasons: list[str] = []
        if sid and sid in manual_set:
            reasons.append("manual_excluded")
        if _layer1_hit(rec):
            reasons.append("layer1_metadata")
        if _layer2_hit(rec):
            reasons.append("layer2_text_code_tool")
        if _layer3_ocr_hit(rec):
            reasons.append("layer3_image_ocr")
        if reasons:
            direct_reasons[sid] = reasons
            gid = _group_id(rec)
            if gid is not None:
                excluded_groups.add(gid)

    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for rec in records:
        sid = _record_id(rec)
        gid = _group_id(rec)
        if sid in direct_reasons:
            item = dict(rec)
            item["_exclude_reasons"] = direct_reasons[sid]
            excluded.append(item)
        elif gid is not None and gid in excluded_groups:
            item = dict(rec)
            item["_exclude_reasons"] = ["group_id_propagated"]
            excluded.append(item)
        else:
            kept.append(rec)

    return kept, excluded


def _ids_sha256(ids: list[str]) -> str:
    return sha256_text("\n".join(ids))


def freeze_subset_manifest(
    benchmark: str,
    records: list[dict[str, Any]],
    *,
    sample_size: int | None = None,
    seed: int = 42,
    stratify_key: str | None = None,
    manual_excluded_ids: set[str] | list[str] | tuple[str, ...] | None = None,
    out_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Freeze deterministic stratified Fast subset, disjoint holdout, and exclusion manifests."""
    kept, excluded = filter_non_coding_items(records, manual_excluded_ids=manual_excluded_ids)
    excluded_ids = sorted(_record_id(r) for r in excluded)
    full_kept_ids = sorted(_record_id(r) for r in kept)

    if sample_size is None or sample_size >= len(kept):
        selected_ids = list(full_kept_ids)
    elif sample_size <= 0:
        selected_ids = []
    elif stratify_key:
        rng = random.Random(seed)
        buckets: dict[str, list[str]] = defaultdict(list)
        for rec in kept:
            key = str(rec.get(stratify_key, "__none__"))
            buckets[key].append(_record_id(rec))
        for bucket in buckets.values():
            bucket.sort()
            rng.shuffle(bucket)

        total = len(kept)
        quotas: dict[str, int] = {}
        remainders: list[tuple[float, str]] = []
        allocated = 0
        for key in sorted(buckets.keys()):
            exact = sample_size * (len(buckets[key]) / total)
            base = int(exact)
            quotas[key] = base
            allocated += base
            remainders.append((exact - base, key))

        remainders.sort(key=lambda pair: (-pair[0], pair[1]))
        idx = 0
        while allocated < sample_size and idx < len(remainders):
            _, key = remainders[idx]
            if quotas[key] < len(buckets[key]):
                quotas[key] += 1
                allocated += 1
            idx += 1

        chosen: list[str] = []
        for key in sorted(buckets.keys()):
            chosen.extend(buckets[key][: quotas[key]])
        selected_ids = sorted(chosen)
    else:
        rng = random.Random(seed)
        pool = list(full_kept_ids)
        rng.shuffle(pool)
        selected_ids = sorted(pool[:sample_size])

    selected_set = set(selected_ids)
    holdout_ids = sorted(sid for sid in full_kept_ids if sid not in selected_set)

    display_tags: list[str] = []
    if excluded_ids:
        display_tags.append("[Filtered-Subset]")
    if len(selected_ids) < len(full_kept_ids):
        display_tags.append(f"[Subset {len(selected_ids)}/{len(full_kept_ids)}]")

    manifest: dict[str, Any] = {
        "benchmark": benchmark,
        "seed": seed,
        "stratify_key": stratify_key,
        "total_input_count": len(records),
        "kept_count": len(full_kept_ids),
        "sample_count": len(selected_ids),
        "holdout_count": len(holdout_ids),
        "excluded_count": len(excluded_ids),
        "display_tags": display_tags,
        "sample_ids": selected_ids,
        "holdout_ids": holdout_ids,
        "excluded_ids": excluded_ids,
        "sample_ids_sha256": _ids_sha256(selected_ids),
        "holdout_ids_sha256": _ids_sha256(holdout_ids),
        "excluded_ids_sha256": _ids_sha256(excluded_ids),
    }

    if out_dir is not None:
        target = Path(out_dir)
        target.mkdir(parents=True, exist_ok=True)
        dump_json(target / "sample_ids.json", selected_ids)
        dump_json(target / "holdout_ids.json", holdout_ids)
        dump_json(target / "excluded_ids.json", excluded_ids)
        dump_json(target / "manifest.json", manifest)

    return manifest
