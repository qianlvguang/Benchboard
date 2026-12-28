"""4-way metrics, Multi-IF per-turn aggregation, MM-IFEval split, Holdout split, and 3-state bootstrap gate."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Any, Iterable, Sequence

# Core 5 pillars (kept strictly independent; never averaged into a single blended score)
PILLARS: tuple[str, ...] = (
    "stem_reasoning",
    "multimodal_vision",
    "world_knowledge",
    "multilingual_eu_americas",
    "instruction_following",
)

# Default non-inferiority delta (pp) from DESIGN.md §4.5
DEFAULT_DELTA_PP: dict[str, float] = {
    "stem_reasoning": 1.5,
    "multimodal_vision": 1.5,
    "world_knowledge": 1.5,
    "multilingual_eu_americas": 2.0,
    "instruction_following": 1.5,
}

# Anomaly red-line thresholds from DESIGN.md §4.5
ANOMALY_THRESHOLDS: dict[str, float] = {
    "e_infer_rate": 0.01,
    "e_judge_rate": 0.005,
    "think_leak_rate": 0.01,
    "repetition_loop_rate": 0.015,
}

COVERAGE_THRESHOLD_FOR_COND_ACC = 0.99


def compute_4way_metrics(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute T = C + I + N + E metrics (with E = E_infer + E_judge).

    Accepted ``outcome`` values:
    - ``C`` / ``CORRECT``
    - ``I`` / ``INCORRECT``
    - ``N`` / ``NOT_ATTEMPTED`` / ``ABSTAIN``
    - ``E_INFER`` (inference error / timeout / empty error)
    - ``E_JUDGE`` (judge parse/API failure)
    """
    c = i = n = e_infer = e_judge = 0
    for rec in records:
        label = str(rec.get("outcome", "")).strip().upper()
        if label in {"C", "CORRECT"}:
            c += 1
        elif label in {"I", "INCORRECT"}:
            i += 1
        elif label in {"N", "NOT_ATTEMPTED", "ABSTAIN"}:
            n += 1
        elif label == "E_INFER":
            e_infer += 1
        elif label == "E_JUDGE":
            e_judge += 1
        else:
            e_infer += 1

    e_total = e_infer + e_judge
    t = c + i + n + e_total
    if t == 0:
        return {
            "T": 0,
            "C": 0,
            "I": 0,
            "N": 0,
            "E": 0,
            "E_infer": 0,
            "E_judge": 0,
            "effective_coverage": 0.0,
            "e_infer_rate": 0.0,
            "e_judge_rate": 0.0,
            "accuracy": 0.0,
            "hallucination_rate": 0.0,
            "abstention_rate": 0.0,
            "conditional_accuracy": None,
            "conditional_accuracy_valid": False,
            "f_score": None,
        }

    effective_coverage = (c + i + n) / t
    accuracy = c / t
    hallucination_rate = i / t
    abstention_rate = n / t
    cond_valid = effective_coverage >= COVERAGE_THRESHOLD_FOR_COND_ACC
    raw_cond_acc = (c / (c + i)) if (c + i) > 0 else 0.0
    conditional_accuracy: float | None = raw_cond_acc if cond_valid else None

    f_score: float | None = None
    if cond_valid:
        denom = accuracy + raw_cond_acc
        f_score = (2.0 * accuracy * raw_cond_acc / denom) if denom > 0 else 0.0

    return {
        "T": t,
        "C": c,
        "I": i,
        "N": n,
        "E": e_total,
        "E_infer": e_infer,
        "E_judge": e_judge,
        "effective_coverage": effective_coverage,
        "e_infer_rate": e_infer / t,
        "e_judge_rate": e_judge / t,
        "accuracy": accuracy,
        "hallucination_rate": hallucination_rate,
        "abstention_rate": abstention_rate,
        "conditional_accuracy": conditional_accuracy,
        "conditional_accuracy_valid": cond_valid,
        "f_score": f_score,
    }


def aggregate_multi_if_turns(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Compute Multi-IF Turn 1/2/3 accuracy, full 3-turn trajectory pass rate, and Turn 1->3 decay."""
    by_sample: dict[str, dict[int, bool]] = defaultdict(dict)
    for rec in records:
        sample_id = str(rec.get("sample_id", ""))
        raw_turn = int(rec.get("turn_idx", 1))
        # Normalize 0-indexed (0,1,2) -> 1-indexed (1,2,3) when 0 is present
        turn = raw_turn + 1 if raw_turn == 0 else raw_turn
        if turn < 1 or turn > 3:
            continue
        passed = bool(rec.get("passed", rec.get("outcome") in {"C", "CORRECT"}))
        by_sample[sample_id][turn] = passed

    turn_stats: dict[str, float] = {}
    for t in (1, 2, 3):
        vals = [turns[t] for turns in by_sample.values() if t in turns]
        turn_stats[f"turn_{t}_accuracy"] = (sum(1 for v in vals if v) / len(vals)) if vals else 0.0

    full_samples = [turns for turns in by_sample.values() if all(t in turns for t in (1, 2, 3))]
    full_pass = (
        sum(1 for turns in full_samples if turns[1] and turns[2] and turns[3]) / len(full_samples)
        if full_samples
        else 0.0
    )
    decay_1_to_3 = turn_stats["turn_1_accuracy"] - turn_stats["turn_3_accuracy"]

    return {
        "num_samples": len(by_sample),
        "num_full_3turn_samples": len(full_samples),
        "turn_1_accuracy": turn_stats["turn_1_accuracy"],
        "turn_2_accuracy": turn_stats["turn_2_accuracy"],
        "turn_3_accuracy": turn_stats["turn_3_accuracy"],
        "full_3turn_pass_rate": full_pass,
        "turn_1_to_3_decay": decay_1_to_3,
        "turn_1_to_3_decay_pp": decay_1_to_3 * 100.0,
    }


def aggregate_mm_ifeval_splits(records: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Report official MM-IFEval Perception-level (P-Level) and Compose-level (C-Level) separately."""
    p_level: list[dict[str, Any]] = []
    c_level: list[dict[str, Any]] = []
    for rec in records:
        lvl = str(rec.get("level") or rec.get("variant") or "").strip().lower()
        if lvl in {"p", "p-level", "p_level", "perception", "perception_level"}:
            p_level.append(rec)
        elif lvl in {"c", "c-level", "c_level", "compose", "compose_level"}:
            c_level.append(rec)
    return {
        "p_level": compute_4way_metrics(p_level),
        "c_level": compute_4way_metrics(c_level),
    }


def split_holdout_views(records: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Split milestone records into Fast-Overlap and Holdout-Only views."""
    fast_overlap: list[dict[str, Any]] = []
    holdout_only: list[dict[str, Any]] = []
    for rec in records:
        role = str(rec.get("holdout_role", "fast_overlap")).strip().lower()
        if role in {"full_only", "holdout_only", "complement_holdout"} or rec.get("holdout_only") is True:
            holdout_only.append(rec)
        else:
            fast_overlap.append(rec)
    return {
        "fast_overlap": fast_overlap,
        "holdout_only": holdout_only,
    }


def paired_bootstrap_delta_ci(
    baseline_scores: Sequence[float] | dict[str, float],
    candidate_scores: Sequence[float] | dict[str, float],
    *,
    group_ids: Sequence[str] | None = None,
    n_bootstrap: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
    scale_pp: bool = True,
) -> dict[str, float]:
    """Deterministic group_id-clustered paired bootstrap CI for (candidate - baseline).

    Inputs are either equal-length sequences (with optional ``group_ids``) or dicts keyed by ``group_id``.
    """
    grouped_b: dict[str, list[float]] = defaultdict(list)
    grouped_c: dict[str, list[float]] = defaultdict(list)

    if isinstance(baseline_scores, dict) and isinstance(candidate_scores, dict):
        keys = sorted(set(baseline_scores.keys()) & set(candidate_scores.keys()))
        if not keys:
            return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_groups": 0}
        for k in keys:
            grouped_b[str(k)].append(float(baseline_scores[k]))
            grouped_c[str(k)].append(float(candidate_scores[k]))
    else:
        b_list = list(baseline_scores)
        c_list = list(candidate_scores)
        if len(b_list) != len(c_list) or len(b_list) == 0:
            return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_groups": 0}
        g_list = list(group_ids) if group_ids is not None else [str(i) for i in range(len(b_list))]
        for b, c, g in zip(b_list, c_list, g_list):
            grouped_b[str(g)].append(float(b))
            grouped_c[str(g)].append(float(c))

    keys = sorted(grouped_b.keys())
    diffs = [
        (sum(grouped_c[k]) / len(grouped_c[k])) - (sum(grouped_b[k]) / len(grouped_b[k]))
        for k in keys
    ]
    n_groups = len(diffs)
    factor = 100.0 if scale_pp else 1.0
    point_est = (sum(diffs) / n_groups) * factor

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_bootstrap):
        sample_sum = 0.0
        for _ in range(n_groups):
            sample_sum += diffs[rng.randrange(n_groups)]
        boot_means.append((sample_sum / n_groups) * factor)

    boot_means.sort()
    lo_idx = max(0, int((alpha / 2.0) * n_bootstrap))
    hi_idx = min(n_bootstrap - 1, int((1.0 - alpha / 2.0) * n_bootstrap))

    return {
        "delta": point_est,
        "ci_low": boot_means[lo_idx],
        "ci_high": boot_means[hi_idx],
        "n_groups": n_groups,
    }


def evaluate_3state_gate(
    delta_pp: float,
    ci_low_pp: float,
    ci_high_pp: float,
    *,
    delta_threshold_pp: float = 1.5,
    anomalies: dict[str, float] | None = None,
) -> str:
    """3-state non-inferiority gate from DESIGN.md §4.5.

    - ``PASS``: ci_low >= -delta_threshold_pp (and no anomaly red-line breach)
    - ``REGRESSION``: (ci_high < 0 and delta < -delta_threshold_pp) or anomaly red-line breach
    - ``INSUFFICIENT_EVIDENCE``: CI straddles -delta_threshold_pp
    """
    if anomalies:
        for key, limit in ANOMALY_THRESHOLDS.items():
            if anomalies.get(key, 0.0) >= limit:
                return "REGRESSION"

    if ci_low_pp >= -delta_threshold_pp:
        return "PASS"
    if ci_high_pp < 0.0 and delta_pp < -delta_threshold_pp:
        return "REGRESSION"
    return "INSUFFICIENT_EVIDENCE"


def build_stage_comparison_report(
    stage_records: dict[str, Sequence[dict[str, Any]]],
    *,
    stages: Sequence[str] = ("A", "M", "P", "C"),
    baseline_stage: str = "A",
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Build cross-stage (A -> M -> P -> C) comparison report keeping 5 pillars strictly independent."""
    active_stages = [s for s in stages if s in stage_records]
    pillars_report: dict[str, dict[str, Any]] = {}

    for pillar in PILLARS:
        pillar_entry: dict[str, Any] = {"stages": {}, "comparisons_vs_baseline": {}}
        for st in active_stages:
            recs = [r for r in stage_records[st] if str(r.get("pillar", "")) == pillar]
            views = split_holdout_views(recs)
            pillar_entry["stages"][st] = {
                "all": compute_4way_metrics(recs),
                "fast_overlap": compute_4way_metrics(views["fast_overlap"]),
                "holdout_only": compute_4way_metrics(views["holdout_only"]),
            }

        if baseline_stage in active_stages:
            base_recs = [r for r in stage_records[baseline_stage] if str(r.get("pillar", "")) == pillar]
            base_map = {
                str(r.get("group_id", r.get("sample_id", idx))): (
                    1.0 if str(r.get("outcome", "")).upper() in {"C", "CORRECT"} else 0.0
                )
                for idx, r in enumerate(base_recs)
            }
            delta_th = DEFAULT_DELTA_PP.get(pillar, 1.5)
            for st in active_stages:
                if st == baseline_stage:
                    continue
                cand_recs = [r for r in stage_records[st] if str(r.get("pillar", "")) == pillar]
                cand_map = {
                    str(r.get("group_id", r.get("sample_id", idx))): (
                        1.0 if str(r.get("outcome", "")).upper() in {"C", "CORRECT"} else 0.0
                    )
                    for idx, r in enumerate(cand_recs)
                }
                ci = paired_bootstrap_delta_ci(base_map, cand_map, n_bootstrap=n_bootstrap, seed=seed)
                metrics = pillar_entry["stages"][st]["all"]
                gate = evaluate_3state_gate(
                    ci["delta"],
                    ci["ci_low"],
                    ci["ci_high"],
                    delta_threshold_pp=delta_th,
                    anomalies={
                        "e_infer_rate": metrics["e_infer_rate"],
                        "e_judge_rate": metrics["e_judge_rate"],
                    },
                )
                pillar_entry["comparisons_vs_baseline"][st] = {
                    **ci,
                    "delta_threshold_pp": delta_th,
                    "gate": gate,
                }
        pillars_report[pillar] = pillar_entry

    return {
        "stages": list(active_stages),
        "baseline_stage": baseline_stage,
        "pillars": pillars_report,
        "note": "Five pillars are reported strictly independently (no blended overall average).",
    }


def render_comparison_markdown(report: dict[str, Any]) -> str:
    """Render a cross-stage comparison report dict to Markdown."""
    stages: list[str] = list(report.get("stages", []))
    baseline = str(report.get("baseline_stage", "A"))
    lines = [
        "# Benchboard Cross-Stage Comparison Report",
        "",
        f"Stages: `{' -> '.join(stages)}` (baseline: `{baseline}`)",
        "",
        "> Note: Five pillars are reported strictly independently (no blended overall average).",
        "",
        "| Pillar | " + " | ".join(f"{s} Acc (%)" for s in stages) + " | Gate vs " + baseline + " |",
        "|---|" + "|".join(["---"] * (len(stages) + 1)) + "|",
    ]
    pillars: dict[str, Any] = report.get("pillars", {})
    for pillar in PILLARS:
        entry = pillars.get(pillar, {})
        st_data = entry.get("stages", {})
        accs = [f"{st_data.get(s, {}).get('all', {}).get('accuracy', 0.0) * 100.0:.2f}" for s in stages]
        comps = entry.get("comparisons_vs_baseline", {})
        gate_parts = [f"{s}: {comps[s]['gate']} ({comps[s]['delta']:+.2f} pp)" for s in stages if s in comps]
        gate_str = "; ".join(gate_parts) if gate_parts else "-"
        lines.append(f"| `{pillar}` | " + " | ".join(accs) + f" | {gate_str} |")
    lines.append("")
    return "\n".join(lines)
