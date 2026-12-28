"""Training recipe validation, dynamic Think On/Off sample ratio, and decontam targets."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchboard.io_utils import load_yaml


REQUIRED_PILLARS = (
    "stem_reasoning",
    "multimodal_vision",
    "world_knowledge",
    "multilingual",
    "instruction_following",
)

BLOCKED_LICENSE_SUBSTRINGS = (
    "logodet-3k",
    "pixmo-points",
)

MIXED_GENERATOR_REPOS = (
    "nvidia/nemotron-post-training-dataset-v2",
)

PROMPT_ONLY_REPOS = (
    "nvidia/nemotron-system-user-instruction-hierarchy-v1",
)

CORE_IF_BENCHMARKS = (
    "ifeval",
    "ifbench",
    "multi_if",
    "mm_ifeval",
    "json_schema_bench",
)


def compute_sample_ratio_from_token_target(
    q_on: float,
    avg_len_on: float,
    avg_len_off: float,
) -> float:
    """Compute required n_off / n_on sample ratio from effective supervised token share q_on.

    Formula:
        n_off / n_on = ((1 - q_on) / q_on) * (avg_len_on / avg_len_off)
    """
    if not (0.0 < q_on < 1.0):
        raise ValueError(f"q_on must be strictly between 0 and 1, got {q_on}")
    if avg_len_on <= 0 or avg_len_off <= 0:
        raise ValueError("avg_len_on and avg_len_off must be positive")
    return ((1.0 - q_on) / q_on) * (avg_len_on / avg_len_off)


def export_decontam_targets(datasets_config_path: str | Path) -> list[dict[str, Any]]:
    """Export all registered evaluation benchmarks as decontamination targets."""
    cfg = load_yaml(datasets_config_path)
    raw = cfg.get("datasets", cfg)
    targets: list[dict[str, Any]] = []

    if isinstance(raw, dict):
        items = raw.items()
    elif isinstance(raw, list):
        items = ((str(x.get("id") or x.get("name")), x) for x in raw if isinstance(x, dict))
    else:
        raise ValueError("datasets config must contain a dict or list under 'datasets'")

    for name, entry in items:
        if not isinstance(entry, dict):
            continue
        targets.append(
            {
                "benchmark": str(name),
                "pillar": entry.get("pillar"),
                "hf_repo": entry.get("hf_repo"),
                "backend_dataset_id": entry.get("backend_dataset_id", str(name)),
                "split": entry.get("split"),
            }
        )
    return sorted(targets, key=lambda t: t["benchmark"])


def validate_recipe(
    recipe_path: str | Path,
    *,
    datasets_config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Validate a Benchboard YAML recipe against DESIGN.md guardrails."""
    recipe = load_yaml(recipe_path)
    errors: list[str] = []
    warnings: list[str] = []

    stage = str(recipe.get("stage", "")).lower()
    is_vertical = bool(recipe.get("is_vertical_pool", False)) or "vertical" in stage

    if is_vertical:
        if recipe.get("adds_eval_pillar") is not False:
            errors.append("Vertical pool must set adds_eval_pillar: false")
        if recipe.get("deducts_general_quota") is not False:
            errors.append("Vertical pool must set deducts_general_quota: false")
    else:
        weights = recipe.get("pillar_weights")
        if isinstance(weights, dict) and weights:
            total_w = sum(float(v) for v in weights.values())
            if abs(total_w - 1.0) > 1e-6:
                errors.append(f"pillar_weights must sum to 1.0, got {total_w:.6f}")

    tier_caps = recipe.get("distill_tier_caps") or {}
    if isinstance(tier_caps, dict) and "tier3_max_share" in tier_caps:
        cap = float(tier_caps["tier3_max_share"])
        if cap > 0.30 + 1e-9:
            errors.append(f"Tier 3 distillation cap must be <= 0.30, got {cap}")

    sources = recipe.get("sources") or []
    for idx, src in enumerate(sources):
        if not isinstance(src, dict):
            continue
        repo = str(src.get("hf_repo") or src.get("repo") or src.get("id") or "")
        repo_low = repo.lower()
        license_status = str(src.get("license_status", "")).lower()
        enabled = bool(src.get("enabled", True))

        # Blocked commercial licenses (LogoDet-3K, pixmo-points)
        license_blocked = (
            license_status in ("blocked", "candidate_only", "research_only")
            or src.get("commercial_license_cleared") is False
        )
        for blocked in BLOCKED_LICENSE_SUBSTRINGS:
            if blocked in repo_low and enabled and not license_blocked:
                errors.append(
                    f"source[{idx}] ({repo}) is blocked from production training "
                    "unless marked license_status: blocked/candidate_only/research_only "
                    "or commercial_license_cleared: false"
                )

        # Mixed generator datasets must specify generator_family / generator split
        for mixed in MIXED_GENERATOR_REPOS:
            if mixed in repo_low:
                gen = src.get("generator_family") or src.get("generator_split")
                if not gen:
                    errors.append(
                        f"source[{idx}] ({repo}) is a mixed-generator dataset and must specify generator_family"
                    )

        # Prompt-only sources require teacher completion marker
        for prompt_only in PROMPT_ONLY_REPOS:
            if prompt_only in repo_low:
                if (
                    not src.get("requires_teacher_completion", False)
                    and not src.get("prompt_only", False)
                    and not src.get("needs_teacher_generation", False)
                ):
                    errors.append(
                        f"source[{idx}] ({repo}) is prompt-only and must set prompt_only: true, "
                        "requires_teacher_completion: true, or needs_teacher_generation: true"
                    )

    if datasets_config_path is not None and not is_vertical:
        targets = export_decontam_targets(datasets_config_path)
        target_pillars = {t["pillar"] for t in targets if t.get("pillar")}
        decontam = recipe.get("decontam_targets") or []
        decontam_set = {str(x) for x in decontam} if isinstance(decontam, list) else set()
        if not decontam_set:
            warnings.append("recipe does not list explicit decontam_targets")
        else:
            missing_if = [b for b in CORE_IF_BENCHMARKS if b not in decontam_set]
            if missing_if:
                warnings.append(f"decontam_targets missing core IF benchmark(s): {missing_if}")
        for pillar in REQUIRED_PILLARS:
            if target_pillars and pillar not in target_pillars:
                warnings.append(f"datasets config missing pillar '{pillar}'")

    return {
        "valid": len(errors) == 0,
        "recipe_path": str(recipe_path),
        "stage": stage,
        "is_vertical_pool": is_vertical,
        "source_count": len(sources),
        "errors": errors,
        "warnings": warnings,
    }
