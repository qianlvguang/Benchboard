"""Execution plan and backend manifest builder for EvalScope, VLMEvalKit, and 4 custom adapters."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from benchboard.io_utils import load_yaml, sha256_text
from benchboard.vision import VISION_TIERS

CUSTOM_ADAPTERS = {
    "mmlu_prox": "benchboard.adapters.mmlu_prox",
    "include_44": "benchboard.adapters.include_44",
    "kaleidoscope": "benchboard.adapters.kaleidoscope",
    "json_schema_bench": "benchboard.adapters.json_schema_bench",
}

OFFICIAL_MODE_DEFAULTS: dict[str, dict[str, Any]] = {
    "think_on_xhigh": {
        "enable_thinking": True,
        "reasoning_effort": "xhigh",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "default_max_tokens": 16384,
    },
    "think_on_medium": {
        "enable_thinking": True,
        "reasoning_effort": "medium",
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 0.0,
        "default_max_tokens": 16384,
    },
    "think_off": {
        "enable_thinking": False,
        "reasoning_effort": None,
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "min_p": 0.0,
        "presence_penalty": 1.5,
        "default_max_tokens": 2048,
    },
}

HIGH_RES_BENCHMARKS = {
    "hrbench",
    "ocrbench_v2",
    "charxiv",
    "mtvqa",
    "zerobench",
}


def _normalize_backend(backend: str) -> str:
    b = backend.strip().lower()
    if b in {"evalscope", "evalscope_native"}:
        return "evalscope"
    if b in {"vlmevalkit", "vlmeval"}:
        return "vlmevalkit"
    if b in CUSTOM_ADAPTERS or b.startswith("adapter:") or b == "custom_adapter":
        return "custom_adapter"
    return b


def _resolve_decoding(mode_name: str, suite_modes: dict[str, Any], bench_entry: dict[str, Any]) -> dict[str, Any]:
    base = dict(OFFICIAL_MODE_DEFAULTS.get(mode_name, OFFICIAL_MODE_DEFAULTS["think_on_xhigh"]))
    cfg = suite_modes.get(mode_name, {})
    if isinstance(cfg, dict):
        for k in ("enable_thinking", "reasoning_effort", "temperature", "top_p", "top_k", "min_p", "presence_penalty"):
            if k in cfg and cfg[k] is not None:
                base[k] = cfg[k]

    # Enforce official baseline guardrails if temperature is missing
    if base.get("enable_thinking"):
        base.setdefault("temperature", 1.0)
        base.setdefault("top_p", 0.95)
        base.setdefault("top_k", 20)
        base.setdefault("min_p", 0.0)
        base.setdefault("presence_penalty", 0.0)
    else:
        base.setdefault("temperature", 0.7)
        base.setdefault("top_p", 0.80)
        base.setdefault("top_k", 20)
        base.setdefault("presence_penalty", 1.5)

    # Resolve max_tokens cap
    max_tokens_by_mode = bench_entry.get("max_tokens_by_mode")
    if isinstance(max_tokens_by_mode, dict) and mode_name in max_tokens_by_mode:
        max_tokens = int(max_tokens_by_mode[mode_name])
    elif "max_tokens" in bench_entry and bench_entry["max_tokens"] is not None:
        max_tokens = int(bench_entry["max_tokens"])
    elif isinstance(cfg, dict) and cfg.get("max_tokens") is not None:
        max_tokens = int(cfg["max_tokens"])
    else:
        max_tokens = int(base.get("default_max_tokens", 16384))

    return {
        "mode": mode_name,
        "enable_thinking": bool(base["enable_thinking"]),
        "reasoning_effort": base.get("reasoning_effort"),
        "temperature": float(base["temperature"]),
        "top_p": float(base["top_p"]),
        "top_k": int(base["top_k"]),
        "min_p": float(base.get("min_p", 0.0)),
        "presence_penalty": float(base.get("presence_penalty", 0.0)),
        "max_tokens": max_tokens,
    }


def _extract_datasets_map(datasets_cfg: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if "datasets" in datasets_cfg and isinstance(datasets_cfg["datasets"], dict):
        return datasets_cfg["datasets"]
    if "datasets" in datasets_cfg and isinstance(datasets_cfg["datasets"], list):
        out: dict[str, dict[str, Any]] = {}
        for item in datasets_cfg["datasets"]:
            if isinstance(item, dict) and "id" in item:
                out[str(item["id"])] = item
        return out
    return {k: v for k, v in datasets_cfg.items() if isinstance(v, dict)}


def _extract_suite_benchmarks(suite_cfg: dict[str, Any]) -> list[dict[str, Any]]:
    raw = suite_cfg.get("benchmarks", [])
    if isinstance(raw, list):
        return [b for b in raw if isinstance(b, dict)]
    if isinstance(raw, dict):
        items: list[dict[str, Any]] = []
        for name, val in raw.items():
            if isinstance(val, dict):
                items.append({"id": name, **val})
        return items
    return []


def _resolve_avg_k(bench_entry: dict[str, Any], mode_name: str) -> int:
    avg_k = bench_entry.get("avg_k", 1)
    if isinstance(avg_k, dict):
        return int(avg_k.get(mode_name, avg_k.get("default", 1)))
    if mode_name == "think_off" and "avg_k_think_off" in bench_entry:
        return int(bench_entry["avg_k_think_off"])
    if mode_name.startswith("think_on") and "avg_k_think_on" in bench_entry:
        return int(bench_entry["avg_k_think_on"])
    return int(avg_k)


def _resolve_vision_config(ds_meta: dict[str, Any], bench_entry: dict[str, Any], bench_id: str) -> dict[str, Any]:
    tier = str(
        bench_entry.get("vision_tier")
        or ds_meta.get("vision_tier")
        or ("high_res" if bench_id.lower() in HIGH_RES_BENCHMARKS else "regular")
    )
    if tier in ("none", "text_only", "text"):
        return {"tier": "none", "grid": 32, "max_pixels": 0, "max_tokens": 0}
    tier_spec = VISION_TIERS.get(tier, VISION_TIERS["regular"])
    return {
        "tier": tier if tier in VISION_TIERS else "regular",
        "grid": 32,
        "max_pixels": int(tier_spec["max_pixels"]),
        "max_tokens": int(tier_spec["max_tokens"]),
    }


def _resolve_languages(languages_cfg: dict[str, Any], suite_cfg: dict[str, Any]) -> list[str]:
    lang_pack = suite_cfg.get("language_pack")
    if isinstance(lang_pack, str) and isinstance(languages_cfg.get(lang_pack), list):
        return [str(x) for x in languages_cfg[lang_pack]]
    if isinstance(languages_cfg.get("packs"), dict) and isinstance(lang_pack, str):
        pack = languages_cfg["packs"].get(lang_pack)
        if isinstance(pack, list):
            return [str(x) for x in pack]
        if isinstance(pack, dict) and isinstance(pack.get("languages"), list):
            return [str(x) for x in pack["languages"]]
    return []


def build_execution_plan(
    suite_path: str | Path,
    datasets_path: str | Path,
    languages_path: str | Path,
    *,
    model_name: str,
    api_base: str,
    modes: list[str] | None = None,
    data_root: str | Path | None = None,
    concurrency: int = 8,
    run_id: str | None = None,
    resume_dir: str | Path | None = None,
    dry_run: bool = True,
) -> dict[str, Any]:
    """Build a complete backend execution manifest without touching remote services."""
    suite_cfg = load_yaml(suite_path) or {}
    datasets_cfg = load_yaml(datasets_path) or {}
    languages_cfg = load_yaml(languages_path) or {}

    datasets_map = _extract_datasets_map(datasets_cfg)
    suite_benchmarks = _extract_suite_benchmarks(suite_cfg)
    suite_modes = suite_cfg.get("modes", {}) if isinstance(suite_cfg.get("modes"), dict) else {}

    if modes is None:
        if suite_modes:
            selected_modes = list(suite_modes.keys())
        else:
            selected_modes = ["think_on_xhigh", "think_off"]
    else:
        selected_modes = list(modes)

    suite_name = str(suite_cfg.get("name") or suite_cfg.get("suite") or Path(suite_path).stem)
    if not run_id:
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        digest = sha256_text(f"{suite_name}:{model_name}:{ts}")[:8]
        run_id = f"{suite_name}_{model_name}_{ts}_{digest}"

    resolved_languages = _resolve_languages(languages_cfg, suite_cfg)
    data_root_str = str(data_root) if data_root is not None else None
    resume_dir_str = str(resume_dir) if resume_dir is not None else None

    tasks: list[dict[str, Any]] = []
    backend_groups: dict[str, list[dict[str, Any]]] = {
        "evalscope": [],
        "vlmevalkit": [],
        "custom_adapter": [],
    }
    total_estimated_requests = 0

    for entry in suite_benchmarks:
        bench_id = str(entry.get("id") or entry.get("benchmark") or entry.get("dataset_id") or "")
        if not bench_id:
            continue
        ds_meta = datasets_map.get(bench_id, {})
        raw_backend = str(entry.get("backend") or ds_meta.get("backend") or "evalscope")
        backend_group = _normalize_backend(raw_backend)
        backend_dataset_id = str(entry.get("backend_dataset_id") or ds_meta.get("backend_dataset_id") or bench_id)
        variant = str(entry.get("variant") or ds_meta.get("variant") or "default")
        holdout_role = str(entry.get("holdout_role") or ds_meta.get("holdout_role") or "fast_overlap")
        pillar = str(entry.get("pillar") or ds_meta.get("pillar") or "unknown")
        vision_cfg = _resolve_vision_config(ds_meta, entry, bench_id)

        # JSONSchemaBench MUST disable constrained decoding
        disable_constrained_decoding = bool(
            entry.get("disable_constrained_decoding")
            or ds_meta.get("disable_constrained_decoding")
            or bench_id.lower() in {"json_schema_bench", "jsonschemabench"}
        )

        adapter_module = None
        if backend_group == "custom_adapter":
            adapter_key = bench_id.lower()
            if raw_backend.startswith("adapter:"):
                adapter_key = raw_backend.split(":", 1)[1].lower()
            elif raw_backend.lower() in CUSTOM_ADAPTERS:
                adapter_key = raw_backend.lower()
            adapter_module = CUSTOM_ADAPTERS.get(adapter_key, f"benchboard.adapters.{adapter_key}")

        base_items = int(entry.get("estimated_items") or entry.get("sample_size") or ds_meta.get("estimated_items") or 0)

        for mode_name in selected_modes:
            decoding = _resolve_decoding(mode_name, suite_modes, entry)
            avg_k = _resolve_avg_k(entry, mode_name)
            est_requests = base_items * avg_k
            total_estimated_requests += est_requests

            task: dict[str, Any] = {
                "run_id": run_id,
                "benchmark": bench_id,
                "variant": variant,
                "pillar": pillar,
                "backend": backend_group,
                "backend_raw": raw_backend,
                "backend_dataset_id": backend_dataset_id,
                "adapter_module": adapter_module,
                "mode": mode_name,
                "decoding": decoding,
                "avg_k": avg_k,
                "sample_size": entry.get("sample_size"),
                "per_lang_cap": entry.get("per_lang_cap"),
                "estimated_items": base_items,
                "estimated_requests": est_requests,
                "holdout_role": holdout_role,
                "holdout_only": holdout_role in {"full_only", "holdout_only"},
                "vision": vision_cfg,
                "disable_constrained_decoding": disable_constrained_decoding,
                "judge_protocol": entry.get("judge_protocol") or ds_meta.get("judge_protocol"),
                "local_path": ds_meta.get("local_path_override") or (
                    str(Path(data_root_str) / bench_id) if data_root_str else None
                ),
            }
            tasks.append(task)
            backend_groups.setdefault(backend_group, []).append(task)

    request_budget_cap = suite_cfg.get("request_budget_cap")
    token_budget_cap = suite_cfg.get("token_budget_cap")

    return {
        "schema_version": "1.0",
        "run_id": run_id,
        "suite": suite_name,
        "model_name": model_name,
        "api_base": api_base,
        "modes": selected_modes,
        "concurrency": int(concurrency),
        "data_root": data_root_str,
        "resume_dir": resume_dir_str,
        "dry_run": bool(dry_run),
        "languages": resolved_languages,
        "budgets": {
            "request_budget_cap": request_budget_cap,
            "token_budget_cap": token_budget_cap,
            "estimated_total_requests": total_estimated_requests,
            "within_request_cap": (
                total_estimated_requests <= int(request_budget_cap)
                if request_budget_cap is not None
                else None
            ),
        },
        "summary": {
            "task_count": len(tasks),
            "evalscope_tasks": len(backend_groups.get("evalscope", [])),
            "vlmevalkit_tasks": len(backend_groups.get("vlmevalkit", [])),
            "custom_adapter_tasks": len(backend_groups.get("custom_adapter", [])),
            "holdout_only_tasks": sum(1 for t in tasks if t["holdout_only"]),
        },
        "manifests": backend_groups,
        "tasks": tasks,
    }
