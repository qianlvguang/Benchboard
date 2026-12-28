"""Online/offline dataset fetch planner and gated-dataset preflight checks."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from benchboard.io_utils import load_yaml


DEFAULT_GATED_BENCHMARKS = frozenset({"gpqa_diamond", "hle"})


def _extract_datasets_map(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    raw = config.get("datasets", config)
    if isinstance(raw, list):
        result: dict[str, dict[str, Any]] = {}
        for item in raw:
            if isinstance(item, dict):
                key = str(item.get("id") or item.get("name") or item.get("backend_dataset_id") or "")
                if key:
                    result[key] = item
        return result
    if isinstance(raw, dict):
        return {str(k): v for k, v in raw.items() if isinstance(v, dict)}
    raise ValueError("datasets config must contain a dict or list under 'datasets'")


def _resolve_local_path(entry: dict[str, Any], name: str, data_root: Path | None) -> Path | None:
    override = entry.get("local_path_override")
    if override:
        return Path(str(override)).expanduser()
    if data_root is not None:
        return data_root / name
    return None


def plan_fetch(
    datasets_config_path: str | Path,
    *,
    suite_benchmarks: list[str] | set[str] | tuple[str, ...] | None = None,
    data_root: str | Path | None = None,
    hf_token: str | None = None,
    hf_endpoint: str | None = None,
) -> dict[str, Any]:
    """Build a dry-run-safe fetch plan for datasets and fail fast on missing gated auth.

    Checks:
    - Required metadata contract keys (`backend`, `hf_repo`, `revision`, `split`, `gated`)
      are surfaced in each plan entry.
    - Gated datasets (including `gpqa_diamond` and `hle`) must either have a resolved local
      directory/file that exists on disk OR a non-empty Hugging Face token (`hf_token` or
      `HF_TOKEN` env var). Otherwise raises `ValueError` immediately.
    """
    cfg = load_yaml(datasets_config_path)
    datasets = _extract_datasets_map(cfg)

    resolved_root = Path(data_root).expanduser() if data_root else None
    resolved_token = hf_token if hf_token is not None else os.environ.get("HF_TOKEN")
    resolved_endpoint = hf_endpoint if hf_endpoint is not None else os.environ.get("HF_ENDPOINT")

    if suite_benchmarks is not None:
        target_names = [b for b in suite_benchmarks if b in datasets]
        unknown = [b for b in suite_benchmarks if b not in datasets]
    else:
        target_names = sorted(datasets.keys())
        unknown = []

    items: list[dict[str, Any]] = []
    missing_gated: list[str] = []

    for name in target_names:
        entry = datasets[name]
        gated = bool(entry.get("gated", False)) or name in DEFAULT_GATED_BENCHMARKS
        local_path = _resolve_local_path(entry, name, resolved_root)
        local_exists = bool(local_path and local_path.exists())

        if local_exists:
            mode = "offline"
            status = "local_ready"
        elif gated and not (resolved_token and str(resolved_token).strip()):
            mode = "online"
            status = "missing_gated_auth"
            missing_gated.append(name)
        else:
            mode = "online"
            status = "planned_download"

        items.append(
            {
                "benchmark": name,
                "backend": entry.get("backend"),
                "backend_dataset_id": entry.get("backend_dataset_id", name),
                "hf_repo": entry.get("hf_repo"),
                "revision": entry.get("revision"),
                "split": entry.get("split"),
                "gated": gated,
                "mode": mode,
                "status": status,
                "local_path": str(local_path) if local_path else None,
                "local_exists": local_exists,
                "hf_endpoint": resolved_endpoint,
            }
        )

    if missing_gated:
        joined = ", ".join(sorted(missing_gated))
        raise ValueError(
            f"Gated dataset(s) missing both local files and HF_TOKEN: {joined}. "
            "Provide local_path_override/--data-root or set HF_TOKEN."
        )

    return {
        "dry_run": True,
        "datasets_config_path": str(datasets_config_path),
        "data_root": str(resolved_root) if resolved_root else None,
        "hf_endpoint": resolved_endpoint,
        "hf_token_present": bool(resolved_token and str(resolved_token).strip()),
        "total_datasets": len(items),
        "offline_ready": sum(1 for x in items if x["status"] == "local_ready"),
        "planned_downloads": sum(1 for x in items if x["status"] == "planned_download"),
        "unknown_benchmarks": unknown,
        "items": items,
    }
