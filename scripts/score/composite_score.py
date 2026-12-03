#!/usr/bin/env python3
"""Combine all tier results into a single ranked table.

Reads per-tier outputs (tier 1 sequence checks, tier 2 annotation, tier 3
log-likelihood) and control-arm or candidate metadata, then joins them into
one table with a composite viability score.

Primary scoring mode — Delta LL (requires --tier3-generic):
    delta_loglik = LL_finetuned - LL_generic
    Candidates ranked by delta_loglik descending.

    The delta captures what the fine-tuned model learned beyond the generic
    base. Functional variants shift more positively under fine-tuning than
    random ones (Cohen's d ≈ 0.70 on controls, vs 0.49 for raw LL).

Fallback — Raw LL (when --tier3-generic is not provided):
    Candidates ranked by mean_loglik descending.

Tier 4 (structure) is accepted but optional. AF2/ESMFold pLDDT showed no
discrimination for gp22 (797 aa) on controls, so it is excluded from the
composite by default. Pass --use-tier4 to include it.

Outputs (in --outdir):
  composite_scores.tsv      full table, all tiers + composites
  composite_summary.json    separation stats for each scoring mode
  score_distribution.tsv    per-class score summaries for the thesis

Usage:
    python -I scripts/score/composite_score.py \\
        --controls data/reference/controls/controls.tsv \\
        --tier3 results/score/loglikelihood_evo2_finetuned/loglikelihood_scores.tsv \\
        --tier3-generic results/score/loglikelihood_evo2_generic/loglikelihood_scores.tsv
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "project.yaml"


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def read_tsv(path, key_col="name"):
    """Read a TSV and return {key: row_dict}."""
    if not path or not os.path.exists(path):
        return {}
    rows = {}
    with open(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows[row[key_col]] = row
    return rows


def read_parquet_as_dict(path, key_col="seq_id"):
    """Read a Parquet file and return {key: row_dict}."""
    if not path or not os.path.exists(path):
        return {}
    try:
        import pandas as pd
        df = pd.read_parquet(path)
        return {row[key_col]: row.to_dict() for _, row in df.iterrows()}
    except ImportError:
        return {}


def safe_float(val, default=0.0):
    try:
        v = float(val)
        if v != v:  # NaN
            return default
        return v
    except (TypeError, ValueError):
        return default


def normalize_minmax(values):
    """Min-max normalize a list of floats to [0, 1]."""
    vals = [v for v in values if v == v]  # drop NaN
    if not vals:
        return [0.0] * len(values)
    lo, hi = min(vals), max(vals)
    if hi == lo:
        return [0.5] * len(values)
    return [(v - lo) / (hi - lo) if v == v else 0.0 for v in values]


def compute_composite(components):
    """Geometric mean of positive components."""
    pos = [c for c in components if c is not None and c > 0]
    if not pos:
        return 0.0
    product = 1.0
    for c in pos:
        product *= c
    return product ** (1.0 / len(pos))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--controls", type=Path, default=None,
                        help="control-arm metadata TSV (omit for candidate mode)")
    parser.add_argument("--tier1", type=Path, default=None,
                        help="tier1_summary.tsv")
    parser.add_argument("--tier3", type=Path, default=None,
                        help="loglikelihood_scores.tsv (fine-tuned model)")
    parser.add_argument("--tier3-generic", type=Path, default=None,
                        help="loglikelihood_scores.tsv (generic model, enables delta scoring)")
    parser.add_argument("--tier4-plddt", type=Path, default=None,
                        help="structure_scores.tsv (optional, excluded from composite by default)")
    parser.add_argument("--tier4-foldseek", type=Path, default=None,
                        help="foldseek TSV (optional, excluded from composite by default)")
    parser.add_argument("--use-tier4", action="store_true",
                        help="Include tier 4 structure scores in composite (off by default)")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--outdir", type=Path,
                        default=REPO_ROOT / "results" / "score" / "composite")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load tier results
    tier1 = read_tsv(args.tier1, key_col="name") if args.tier1 else {}

    def _load_tier(path, tsv_key="name", parquet_key="seq_id"):
        if not path:
            return {}
        if str(path).endswith(".parquet"):
            return read_parquet_as_dict(path, key_col=parquet_key)
        return read_tsv(path, key_col=tsv_key)

    tier3 = _load_tier(args.tier3)
    tier3_generic = _load_tier(args.tier3_generic)
    has_delta = bool(tier3_generic)
    tier4_plddt = _load_tier(args.tier4_plddt)
    tier4_fs = _load_tier(args.tier4_foldseek, tsv_key="seq_id", parquet_key="seq_id")

    # Determine mode: control-arm (with metadata) or candidate (names from scores)
    controls = {}
    if args.controls and os.path.exists(args.controls):
        controls = read_tsv(args.controls, key_col="name")

    if controls:
        names = list(controls.keys())
        mode = "controls"
        print(f"Control mode: {len(names)} sequences")
    else:
        names = sorted(set(tier3.keys()) | set(tier3_generic.keys()))
        mode = "candidates"
        print(f"Candidate mode: {len(names)} sequences (from LL score files)")

    # Build combined rows
    rows = []
    for name in names:
        ctrl = controls.get(name, {})
        t1 = tier1.get(name, {})
        t3 = tier3.get(name, {})
        t3g = tier3_generic.get(name, {})
        t4p = tier4_plddt.get(name, {})
        t4f = tier4_fs.get(name, {})

        ll_ft = safe_float(t3.get("mean_loglik"))
        ll_gen = safe_float(t3g.get("mean_loglik"))

        row = {
            "name": name,
            "class": ctrl.get("class", "candidate"),
            "phenotype": ctrl.get("phenotype", ""),
            "n_mutations": int(ctrl.get("n_mutations", 0)),
            "length_bp": int(ctrl.get("length_bp", 0)) or int(safe_float(t3.get("length_bp"))),
            "gc": safe_float(ctrl.get("gc")),
            # Tier 1
            "tier1_pass": t1.get("tier1_pass", ""),
            "tier1_reasons": t1.get("tier1_reasons", ""),
            # Tier 3
            "mean_loglik": ll_ft,
            # Tier 4 structure
            "mean_plddt": safe_float(t4p.get("mean_plddt")),
            "tmscore_to_wt": safe_float(t4f.get("tmscore",
                                        t4p.get("tmscore_to_wt"))),
        }
        if has_delta:
            row["mean_loglik_generic"] = ll_gen
            row["delta_loglik"] = ll_ft - ll_gen if (ll_ft and ll_gen) else 0.0
        rows.append(row)

    # Normalize log-likelihood across the cohort for composite scoring
    logliks = [r["mean_loglik"] for r in rows]
    plddts = [r["mean_plddt"] for r in rows]
    loglik_norms = normalize_minmax(logliks)
    plddt_norms = [p / 100.0 for p in plddts]

    # Delta LL normalization (when generic scores are provided)
    if has_delta:
        deltas = [r["delta_loglik"] for r in rows]
        delta_norms = normalize_minmax(deltas)
    else:
        delta_norms = [None] * len(rows)

    use_tier4 = args.use_tier4

    for i, row in enumerate(rows):
        row["loglik_norm"] = round(loglik_norms[i], 4)
        row["plddt_norm"] = round(plddt_norms[i], 4)

        raw_components = [loglik_norms[i]]
        if use_tier4:
            raw_components.append(plddt_norms[i])
            raw_components.append(row["tmscore_to_wt"])
        row["composite_score"] = round(compute_composite(raw_components), 4)

        if has_delta:
            row["delta_loglik_norm"] = round(delta_norms[i], 4)
            delta_components = [delta_norms[i]]
            if use_tier4:
                delta_components.append(plddt_norms[i])
                delta_components.append(row["tmscore_to_wt"])
            row["composite_delta"] = round(compute_composite(delta_components), 4)

    # Primary sort: delta LL composite if available, else raw LL composite
    sort_key = "composite_delta" if has_delta else "composite_score"
    rows.sort(key=lambda r: r.get(sort_key, 0), reverse=True)

    # Write full table
    fieldnames = [
        "name", "class", "phenotype", "n_mutations", "length_bp", "gc",
        "tier1_pass", "tier1_reasons",
        "mean_loglik", "loglik_norm",
        "mean_plddt", "plddt_norm",
        "tmscore_to_wt",
        "composite_score",
    ]
    if has_delta:
        fieldnames.extend([
            "mean_loglik_generic", "delta_loglik", "delta_loglik_norm",
            "composite_delta",
        ])
    tsv_path = args.outdir / "composite_scores.tsv"
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    # Per-class summary
    classes = {}
    for r in rows:
        cls = r["class"]
        if cls not in classes:
            classes[cls] = []
        classes[cls].append(r)

    dist_rows = []
    for cls, members in sorted(classes.items()):
        scores = [m["composite_score"] for m in members]
        logliks_cls = [m["mean_loglik"] for m in members if m["mean_loglik"] != 0]
        plddts_cls = [m["mean_plddt"] for m in members if m["mean_plddt"] != 0]

        n = len(scores)
        mean_s = sum(scores) / n if n else 0
        min_s = min(scores) if scores else 0
        max_s = max(scores) if scores else 0

        dist_rows.append({
            "class": cls,
            "n": n,
            "composite_mean": f"{mean_s:.4f}",
            "composite_min": f"{min_s:.4f}",
            "composite_max": f"{max_s:.4f}",
            "loglik_mean": f"{sum(logliks_cls)/len(logliks_cls):.4f}" if logliks_cls else "",
            "plddt_mean": f"{sum(plddts_cls)/len(plddts_cls):.1f}" if plddts_cls else "",
        })

    dist_path = args.outdir / "score_distribution.tsv"
    with open(dist_path, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["class", "n", "composite_mean", "composite_min",
                         "composite_max", "loglik_mean", "plddt_mean"],
            delimiter="\t",
        )
        writer.writeheader()
        writer.writerows(dist_rows)

    # Separation analysis (control mode only — needs class labels)
    def compute_separation(rows, score_key):
        func = [r[score_key] for r in rows if r["phenotype"] == "functional"]
        rand = [r[score_key] for r in rows if r["class"] == "random_control"]
        wt = [r[score_key] for r in rows if r["class"] == "wild_type"]
        result = {
            "score_key": score_key,
            "wt": wt[0] if wt else None,
            "functional_mean": sum(func) / len(func) if func else None,
            "random_mean": sum(rand) / len(rand) if rand else None,
        }
        if func and rand:
            result["functional_min"] = min(func)
            result["random_max"] = max(rand)
            result["separation"] = round(min(func) - max(rand), 6)
        return result

    summary = {"n_total": len(rows), "mode": mode}

    if mode == "controls":
        sep_raw = compute_separation(rows, "composite_score")
        summary.update({
            "n_wild_type": sum(1 for r in rows if r["class"] == "wild_type"),
            "n_known_mutants": sum(1 for r in rows if r["class"] == "known_mutant"),
            "n_random_controls": sum(1 for r in rows if r["class"] == "random_control"),
            "raw_ll": sep_raw,
        })
        if has_delta:
            summary["delta_ll"] = compute_separation(rows, "composite_delta")
    else:
        sort_key = "composite_delta" if has_delta else "composite_score"
        all_scores = [r[sort_key] for r in rows]
        summary.update({
            "score_key": sort_key,
            "mean": sum(all_scores) / len(all_scores) if all_scores else 0,
            "min": min(all_scores) if all_scores else 0,
            "max": max(all_scores) if all_scores else 0,
        })
        if has_delta:
            deltas_raw = [r["delta_loglik"] for r in rows]
            summary["delta_loglik_mean"] = sum(deltas_raw) / len(deltas_raw) if deltas_raw else 0
            summary["delta_loglik_min"] = min(deltas_raw) if deltas_raw else 0
            summary["delta_loglik_max"] = max(deltas_raw) if deltas_raw else 0

    summary_path = args.outdir / "composite_summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    # Print report
    print()
    print("=" * 68)
    if mode == "controls":
        print("COMPOSITE SCORING — CONTROL ARM")
    else:
        print("COMPOSITE SCORING — CANDIDATES")
    print("=" * 68)

    for dr in dist_rows:
        print(f"  {dr['class']:<20} n={dr['n']:<4} composite={dr['composite_mean']}")

    if mode == "controls":
        def print_sep(label, sep):
            print(f"\n  --- {label} ---")
            if sep.get("wt") is not None:
                print(f"  WT score:            {sep['wt']:.4f}")
            if sep.get("functional_mean") is not None:
                print(f"  Functional mean:     {sep['functional_mean']:.4f}  "
                      f"(min={sep.get('functional_min', '?'):.4f})")
            if sep.get("random_mean") is not None:
                print(f"  Random mean:         {sep['random_mean']:.4f}  "
                      f"(max={sep.get('random_max', '?'):.4f})")
            if "separation" in sep:
                s = sep["separation"]
                verdict = "CLEAN" if s > 0 else "OVERLAPPING"
                print(f"  Separation:          {s:.6f}  [{verdict}]")

        print_sep("Raw LL composite", summary["raw_ll"])
        if has_delta:
            print_sep("Delta LL composite (finetuned - generic)", summary["delta_ll"])
    else:
        sort_key = "composite_delta" if has_delta else "composite_score"
        print(f"\n  Ranked by: {sort_key}")
        print(f"  Score range: [{summary['min']:.4f}, {summary['max']:.4f}]")
        print(f"  Score mean:  {summary['mean']:.4f}")
        if has_delta:
            print(f"  Delta LL range: [{summary['delta_loglik_min']:.6f}, {summary['delta_loglik_max']:.6f}]")
        print(f"\n  Top 10:")
        for r in rows[:10]:
            score = r.get(sort_key, 0)
            delta = f"  delta={r.get('delta_loglik', 0):.6f}" if has_delta else ""
            print(f"    {r['name']:<30s} {sort_key}={score:.4f}{delta}")

    print()
    print(f"  {tsv_path}")
    print(f"  {dist_path}")
    print(f"  {summary_path}")
    print("=" * 68)

    return 0


if __name__ == "__main__":
    sys.exit(main())
