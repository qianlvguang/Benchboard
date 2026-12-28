"""Unified CLI for Benchboard (probe / fetch / freeze / run / aggregate / recipe)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence

from benchboard.aggregate import build_stage_comparison_report, render_comparison_markdown
from benchboard.fetch import plan_fetch
from benchboard.io_utils import REPO_ROOT, dump_json, load_json, load_yaml, read_jsonl
from benchboard.probe import probe_endpoint
from benchboard.recipes import (
    compute_sample_ratio_from_token_target,
    export_decontam_targets,
    validate_recipe,
)
from benchboard.runner import build_execution_plan
from benchboard.subsets import freeze_subset_manifest

CONFIGS_DIR = REPO_ROOT / "configs"
DEFAULT_DATASETS_YAML = CONFIGS_DIR / "datasets.yaml"
DEFAULT_LANGUAGES_YAML = CONFIGS_DIR / "languages.yaml"
DEFAULT_SUITES_DIR = CONFIGS_DIR / "suites"
DEFAULT_RECIPES_DIR = CONFIGS_DIR / "recipes"


def _resolve_suite_path(suite: str) -> Path:
    p = Path(suite)
    if p.exists():
        return p
    candidate = DEFAULT_SUITES_DIR / f"{suite}.yaml"
    if candidate.exists():
        return candidate
    return candidate


def _cmd_probe(args: argparse.Namespace) -> int:
    result = probe_endpoint(
        args.api_base,
        args.model,
        api_key=args.api_key or "",
        timeout=args.timeout,
        requested_max_tokens=args.max_tokens,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


def _cmd_fetch(args: argparse.Namespace) -> int:
    suite_benchmarks: list[str] | None = None
    if args.suite:
        suite_path = _resolve_suite_path(args.suite)
        suite_cfg = load_yaml(suite_path) or {}
        raw = suite_cfg.get("benchmarks", [])
        if isinstance(raw, list):
            suite_benchmarks = [str(b.get("id") or b.get("benchmark")) for b in raw if isinstance(b, dict)]
        elif isinstance(raw, dict):
            suite_benchmarks = [str(k) for k in raw.keys()]

    plan = plan_fetch(
        Path(args.datasets) if args.datasets else DEFAULT_DATASETS_YAML,
        suite_benchmarks=suite_benchmarks,
        data_root=args.data_root,
        hf_token=args.hf_token,
        hf_endpoint=args.hf_endpoint,
    )
    plan["dry_run"] = bool(args.dry_run)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


def _cmd_freeze(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    if in_path.suffix.lower() == ".jsonl":
        records = read_jsonl(in_path)
    else:
        data = load_json(in_path)
        records = list(data) if isinstance(data, list) else []
    manifest = freeze_subset_manifest(
        args.benchmark,
        records,
        sample_size=args.sample_size,
        seed=args.seed,
        stratify_key=args.stratify_key,
        out_dir=args.out_dir,
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))
    return 0


def _cmd_run(args: argparse.Namespace) -> int:
    suite_path = _resolve_suite_path(args.suite)
    modes = [m.strip() for m in args.modes.split(",") if m.strip()] if args.modes else None
    plan = build_execution_plan(
        suite_path,
        Path(args.datasets) if args.datasets else DEFAULT_DATASETS_YAML,
        Path(args.languages) if args.languages else DEFAULT_LANGUAGES_YAML,
        model_name=args.model,
        api_base=args.api_base,
        modes=modes,
        data_root=args.data_root,
        concurrency=args.concurrency,
        run_id=args.run_id,
        resume_dir=args.resume_dir,
        dry_run=bool(args.dry_run),
    )
    if args.out:
        dump_json(args.out, plan)
    print(json.dumps(plan, ensure_ascii=False, indent=2))
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    stage_records: dict[str, list[dict[str, Any]]] = {}
    for spec in args.stage or []:
        if "=" not in spec:
            raise ValueError(f"Expected STAGE=PATH for --stage, got: {spec!r}")
        stage_name, path_str = spec.split("=", 1)
        p = Path(path_str)
        stage_records[stage_name.strip()] = (
            read_jsonl(p) if p.suffix.lower() == ".jsonl" else list(load_json(p))
        )
    report = build_stage_comparison_report(
        stage_records,
        baseline_stage=args.baseline,
        n_bootstrap=args.n_bootstrap,
        seed=args.seed,
    )
    if args.out_json:
        dump_json(args.out_json, report)
    if args.out_md:
        md = render_comparison_markdown(report)
        Path(args.out_md).write_text(md, encoding="utf-8")
    if args.format == "markdown":
        print(render_comparison_markdown(report))
    else:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


def _cmd_recipe_validate(args: argparse.Namespace) -> int:
    ds_path = Path(args.datasets) if args.datasets else DEFAULT_DATASETS_YAML
    if args.all:
        paths = sorted(DEFAULT_RECIPES_DIR.glob("*.yaml"))
        results: list[dict[str, Any]] = []
        any_failed = False
        for p in paths:
            res = validate_recipe(p, datasets_config_path=ds_path)
            results.append({"recipe": p.name, **res})
            if not res.get("valid", True):
                any_failed = True
        print(json.dumps({"recipes": results, "all_valid": not any_failed}, ensure_ascii=False, indent=2))
        return 1 if any_failed else 0
    if not args.path:
        raise ValueError("Provide a recipe path or --all")
    res = validate_recipe(args.path, datasets_config_path=ds_path)
    print(json.dumps(res, ensure_ascii=False, indent=2))
    return 0 if res.get("valid", True) else 1


def _cmd_recipe_sample_ratio(args: argparse.Namespace) -> int:
    ratio = compute_sample_ratio_from_token_target(args.q_on, args.len_on, args.len_off)
    out = {
        "q_on": args.q_on,
        "avg_len_on": args.len_on,
        "avg_len_off": args.len_off,
        "n_off_per_n_on": round(ratio, 4),
    }
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


def _cmd_recipe_decontam_targets(args: argparse.Namespace) -> int:
    ds_path = Path(args.datasets) if args.datasets else DEFAULT_DATASETS_YAML
    targets = export_decontam_targets(ds_path)
    print(json.dumps({"count": len(targets), "targets": targets}, ensure_ascii=False, indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="benchboard", description="Benchboard CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    # probe
    p_probe = sub.add_parser("probe", help="Probe a vLLM OpenAI-compatible endpoint")
    p_probe.add_argument("--api-base", required=True)
    p_probe.add_argument("--model", required=True)
    p_probe.add_argument("--api-key", default="")
    p_probe.add_argument("--timeout", type=float, default=30.0)
    p_probe.add_argument("--max-tokens", type=int, default=32768)
    p_probe.set_defaults(func=_cmd_probe)

    # fetch (safe --dry-run default)
    p_fetch = sub.add_parser("fetch", help="Plan or pre-fetch benchmark datasets")
    p_fetch.add_argument("--suite", default="fast_gate")
    p_fetch.add_argument("--datasets", default=None)
    p_fetch.add_argument("--data-root", default=None)
    p_fetch.add_argument("--hf-token", default=None)
    p_fetch.add_argument("--hf-endpoint", default=None)
    p_fetch.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True)
    p_fetch.set_defaults(func=_cmd_fetch)

    # freeze
    p_freeze = sub.add_parser("freeze", help="Freeze deterministic stratified non-coding subset")
    p_freeze.add_argument("--benchmark", required=True)
    p_freeze.add_argument("--input", required=True)
    p_freeze.add_argument("--sample-size", type=int, default=None)
    p_freeze.add_argument("--seed", type=int, default=42)
    p_freeze.add_argument("--stratify-key", default=None)
    p_freeze.add_argument("--out-dir", default=None)
    p_freeze.set_defaults(func=_cmd_freeze)

    # run (safe --dry-run default)
    p_run = sub.add_parser("run", help="Build or execute a suite evaluation manifest")
    p_run.add_argument("--suite", required=True)
    p_run.add_argument("--model", required=True)
    p_run.add_argument("--api-base", required=True)
    p_run.add_argument("--datasets", default=None)
    p_run.add_argument("--languages", default=None)
    p_run.add_argument("--modes", default=None)
    p_run.add_argument("--data-root", default=None)
    p_run.add_argument("--concurrency", type=int, default=8)
    p_run.add_argument("--run-id", default=None)
    p_run.add_argument("--resume-dir", default=None)
    p_run.add_argument("--out", default=None)
    p_run.add_argument("--dry-run", action=argparse.BooleanOptionalAction, default=True)
    p_run.set_defaults(func=_cmd_run)

    # aggregate
    p_agg = sub.add_parser("aggregate", help="Aggregate stage results into 5-pillar comparison report")
    p_agg.add_argument("--stage", action="append", help="STAGE=PATH (.jsonl or .json)")
    p_agg.add_argument("--baseline", default="A")
    p_agg.add_argument("--n-bootstrap", type=int, default=2000)
    p_agg.add_argument("--seed", type=int, default=42)
    p_agg.add_argument("--format", choices=["json", "markdown"], default="json")
    p_agg.add_argument("--out-json", default=None)
    p_agg.add_argument("--out-md", default=None)
    p_agg.set_defaults(func=_cmd_aggregate)

    # recipe
    p_recipe = sub.add_parser("recipe", help="Recipe validation, sample-ratio, and decontam helpers")
    rsub = p_recipe.add_subparsers(dest="recipe_command", required=True)

    p_rval = rsub.add_parser("validate", help="Validate one or all recipe YAML files")
    p_rval.add_argument("path", nargs="?")
    p_rval.add_argument("--all", action="store_true")
    p_rval.add_argument("--datasets", default=None)
    p_rval.set_defaults(func=_cmd_recipe_validate)

    p_rratio = rsub.add_parser("sample-ratio", help="Compute n_off / n_on from token target q_on")
    p_rratio.add_argument("--q-on", type=float, required=True)
    p_rratio.add_argument("--len-on", type=float, required=True)
    p_rratio.add_argument("--len-off", type=float, required=True)
    p_rratio.set_defaults(func=_cmd_recipe_sample_ratio)

    p_rdec = rsub.add_parser("decontam-targets", help="Export all frozen eval decontamination targets")
    p_rdec.add_argument("--datasets", default=None)
    p_rdec.set_defaults(func=_cmd_recipe_decontam_targets)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
