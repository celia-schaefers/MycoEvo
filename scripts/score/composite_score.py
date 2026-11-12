#!/usr/bin/env python3
"""Combine all tier results into a single ranked table.

Reads per-tier outputs (tier 1 sequence checks, tier 2 annotation, tier 3
log-likelihood, tier 4 structure) and the control-arm metadata, then joins
them into one table with a composite viability score.

The composite score is the product of:
  - tier 3 mean log-likelihood (normalized to [0,1] by min-max over the cohort)
  - tier 4 mean pLDDT / 100
  - tier 4 TM-score to WT (structural similarity)

This score has no absolute meaning — it is a ranking signal whose separation
between known-functional and random controls is the quality metric. The
threshold that best separates those classes becomes the viability floor for
candidate selection (config `selection.viability_score_floor`).

Outputs (in --outdir):
  composite_scores.tsv      full table, all tiers + composite
  composite_summary.json    separation stats, threshold recommendation
  score_distribution.tsv    per-class score summaries for the thesis

Usage:
    python -I scripts/score/composite_score.py \
        --controls data/reference/controls/controls.tsv \
        --tier1 results/filter/tier1_sequence/tier1_summary.tsv \
        --tier3 results/score/loglikelihood/loglikelihood_scores.tsv \
        --tier4-plddt results/score/structure/structure_scores.tsv \
        --tier4-foldseek results/score/foldseek/tier4_foldseek_results.parquet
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


def compute_composite(tier3_norm, plddt_norm, tmscore):
    """Composite viability score — geometric mean of available signals."""
    components = []
    if tier3_norm is not None and tier3_norm > 0:
        components.append(tier3_norm)
    if plddt_norm is not None and plddt_norm > 0:
        components.append(plddt_norm)
    if tmscore is not None and tmscore > 0:
        components.append(tmscore)

    if not components:
        return 0.0
    product = 1.0
    for c in components:
        product *= c
    return product ** (1.0 / len(components))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--controls", type=Path,
                        default=REPO_ROOT / "data" / "reference" / "controls" / "controls.tsv",
                        help="control-arm metadata TSV")
    parser.add_argument("--tier1", type=Path, default=None,
                        help="tier1_summary.tsv")
    parser.add_argument("--tier3", type=Path, default=None,
                        help="loglikelihood_scores.tsv or tier3_likelihood_results.parquet")
    parser.add_argument("--tier4-plddt", type=Path, default=None,
                        help="structure_scores.tsv or tier4_esmfold_results.parquet")
    parser.add_argument("--tier4-foldseek", type=Path, default=None,
                        help="tier4_foldseek_results.parquet or foldseek TSV")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--outdir", type=Path,
                        default=REPO_ROOT / "results" / "score" / "composite")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load control metadata
    controls = read_tsv(args.controls, key_col="name")
    if not controls:
        print("ERROR: no control metadata — run prepare_controls.py first",
              file=sys.stderr)
        return 1

    names = list(controls.keys())
    print(f"Controls: {len(names)} sequences")

    # Load tier results
    tier1 = read_tsv(args.tier1, key_col="name") if args.tier1 else {}
    tier3 = {}
    if args.tier3 and str(args.tier3).endswith(".parquet"):
        tier3 = read_parquet_as_dict(args.tier3, key_col="seq_id")
    elif args.tier3:
        tier3 = read_tsv(args.tier3, key_col="name")

    tier4_plddt = {}
    if args.tier4_plddt and str(args.tier4_plddt).endswith(".parquet"):
        tier4_plddt = read_parquet_as_dict(args.tier4_plddt, key_col="seq_id")
    elif args.tier4_plddt:
        tier4_plddt = read_tsv(args.tier4_plddt, key_col="name")

    tier4_fs = {}
    if args.tier4_foldseek and str(args.tier4_foldseek).endswith(".parquet"):
        tier4_fs = read_parquet_as_dict(args.tier4_foldseek, key_col="seq_id")
    elif args.tier4_foldseek:
        tier4_fs = read_tsv(args.tier4_foldseek, key_col="seq_id")

    # Build combined rows
    rows = []
    for name in names:
        ctrl = controls[name]
        t1 = tier1.get(name, {})
        t3 = tier3.get(name, {})
        t4p = tier4_plddt.get(name, {})
        t4f = tier4_fs.get(name, {})

        rows.append({
            "name": name,
            "class": ctrl.get("class", ""),
            "phenotype": ctrl.get("phenotype", ""),
            "n_mutations": int(ctrl.get("n_mutations", 0)),
            "length_bp": int(ctrl.get("length_bp", 0)),
            "gc": safe_float(ctrl.get("gc")),
            # Tier 1
            "tier1_pass": t1.get("tier1_pass", ""),
            "tier1_reasons": t1.get("tier1_reasons", ""),
            # Tier 3
            "mean_loglik": safe_float(t3.get("mean_loglik")),
            # Tier 4 structure
            "mean_plddt": safe_float(t4p.get("mean_plddt")),
            "tmscore_to_wt": safe_float(t4f.get("tmscore",
                                        t4p.get("tmscore_to_wt"))),
        })

    # Normalize log-likelihood across the cohort for composite scoring
    logliks = [r["mean_loglik"] for r in rows]
    plddts = [r["mean_plddt"] for r in rows]
    loglik_norms = normalize_minmax(logliks)
    plddt_norms = [p / 100.0 for p in plddts]

    for i, row in enumerate(rows):
        row["loglik_norm"] = round(loglik_norms[i], 4)
        row["plddt_norm"] = round(plddt_norms[i], 4)
        row["composite_score"] = round(compute_composite(
            loglik_norms[i],
            plddt_norms[i],
            row["tmscore_to_wt"],
        ), 4)

    # Sort by composite score descending
    rows.sort(key=lambda r: r["composite_score"], reverse=True)

    # Write full table
    fieldnames = [
        "name", "class", "phenotype", "n_mutations", "length_bp", "gc",
        "tier1_pass", "tier1_reasons",
        "mean_loglik", "loglik_norm",
        "mean_plddt", "plddt_norm",
        "tmscore_to_wt",
        "composite_score",
    ]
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

    # Separation analysis
    func_scores = [r["composite_score"] for r in rows
                   if r["phenotype"] in ("functional",)]
    rand_scores = [r["composite_score"] for r in rows
                   if r["class"] == "random_control"]
    wt_score = [r["composite_score"] for r in rows
                if r["class"] == "wild_type"]

    summary = {
        "n_total": len(rows),
        "n_wild_type": len(wt_score),
        "n_known_mutants": sum(1 for r in rows if r["class"] == "known_mutant"),
        "n_random_controls": len(rand_scores),
        "wt_composite": wt_score[0] if wt_score else None,
        "functional_mean": sum(func_scores) / len(func_scores) if func_scores else None,
        "random_mean": sum(rand_scores) / len(rand_scores) if rand_scores else None,
    }

    if func_scores and rand_scores:
        func_min = min(func_scores)
        rand_max = max(rand_scores)
        summary["functional_min"] = func_min
        summary["random_max"] = rand_max
        summary["separation"] = round(func_min - rand_max, 4)
        if summary["separation"] > 0:
            summary["recommended_threshold"] = round(
                (func_min + rand_max) / 2, 4
            )
            summary["threshold_note"] = (
                "midpoint between worst functional and best random — "
                "adjust based on desired sensitivity/specificity tradeoff"
            )
        else:
            summary["recommended_threshold"] = None
            summary["threshold_note"] = (
                "functional and random distributions overlap — the pipeline "
                "cannot cleanly separate them at this tier combination"
            )

    summary_path = args.outdir / "composite_summary.json"
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    # Print report
    print()
    print("=" * 68)
    print("COMPOSITE SCORING — CONTROL ARM")
    print("=" * 68)
    for dr in dist_rows:
        print(f"  {dr['class']:<20} n={dr['n']:<4} composite={dr['composite_mean']}")
    print()
    if wt_score:
        print(f"  WT score:            {wt_score[0]:.4f}")
    if func_scores:
        print(f"  Functional mean:     {summary['functional_mean']:.4f}  "
              f"(min={summary.get('functional_min', '?')})")
    if rand_scores:
        print(f"  Random mean:         {summary['random_mean']:.4f}  "
              f"(max={summary.get('random_max', '?')})")
    if "separation" in summary:
        sep = summary["separation"]
        verdict = "CLEAN" if sep > 0 else "OVERLAPPING"
        print(f"  Separation:          {sep:.4f}  [{verdict}]")
    if summary.get("recommended_threshold"):
        print(f"  Recommended floor:   {summary['recommended_threshold']:.4f}")
    print()
    print(f"  {tsv_path}")
    print(f"  {dist_path}")
    print(f"  {summary_path}")
    print("=" * 68)

    return 0


if __name__ == "__main__":
    sys.exit(main())
