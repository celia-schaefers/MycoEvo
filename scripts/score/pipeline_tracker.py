#!/usr/bin/env python3
"""Merge all pipeline stage outputs into a single provenance table.

Joins generation metadata, tier 1-2 filter results, tier 3-4 scores, and
selection status into one TSV where every generated candidate has a row
showing exactly where it passed or was eliminated.

Usage:
    python -I scripts/score/pipeline_tracker.py \
        --generation results/generate/evo2 \
        --tier1 results/filter/tier1_candidates \
        --tier2 results/filter/tier2_candidates \
        --tier3-ft results/score/loglikelihood_candidates_finetuned \
        --tier3-gen results/score/loglikelihood_candidates_generic \
        --tier4 results/score/structure_candidates \
        --composite results/score/composite_candidates \
        --panel results/select/panel \
        --outdir results/provenance
"""

import argparse
import csv
import json
import os
import sys
from collections import OrderedDict


def read_tsv(path, key_col="name"):
    if not path or not os.path.exists(path):
        return {}
    rows = {}
    with open(path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            if key_col in row:
                rows[row[key_col]] = row
    return rows


def read_fasta_names(path):
    if not path or not os.path.exists(path):
        return set()
    names = set()
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                names.add(line[1:].strip().split()[0])
    return names


def main():
    parser = argparse.ArgumentParser(description="Pipeline provenance tracker")
    parser.add_argument("--generation", default=None, help="Generation output dir")
    parser.add_argument("--tier1", default=None, help="Tier 1 output dir")
    parser.add_argument("--tier2", default=None, help="Tier 2 output dir")
    parser.add_argument("--tier3-ft", default=None, help="Tier 3 fine-tuned scores dir")
    parser.add_argument("--tier3-gen", default=None, help="Tier 3 generic scores dir")
    parser.add_argument("--tier4", default=None, help="Tier 4 structure scores dir")
    parser.add_argument("--composite", default=None, help="Composite scores dir")
    parser.add_argument("--panel", default=None, help="Panel selection dir")
    parser.add_argument("--outdir", default="results/provenance")
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Collect all candidate names from generation
    all_names = set()
    gen_stats = {}
    if args.generation:
        fasta = os.path.join(args.generation, "all_candidates.fasta")
        all_names = read_fasta_names(fasta)
        # Parse mutation count from name (gen_XXXXX_mutNN)
        for name in all_names:
            parts = name.split("_")
            for p in parts:
                if p.startswith("mut"):
                    gen_stats[name] = {"n_mutations": p[3:]}

    # Load each stage
    t1 = read_tsv(os.path.join(args.tier1, "tier1_summary.tsv")) if args.tier1 else {}
    t2 = read_tsv(os.path.join(args.tier2, "tier2_summary.tsv")) if args.tier2 else {}
    t3_ft = read_tsv(os.path.join(args.tier3_ft, "loglikelihood_scores.tsv")) if args.tier3_ft else {}
    t3_gen = read_tsv(os.path.join(args.tier3_gen, "loglikelihood_scores.tsv")) if args.tier3_gen else {}
    t4 = read_tsv(os.path.join(args.tier4, "structure_scores.tsv")) if args.tier4 else {}
    comp = read_tsv(os.path.join(args.composite, "composite_scores.tsv")) if args.composite else {}

    panel_names = set()
    if args.panel:
        panel_fasta = os.path.join(args.panel, "panel.fasta")
        panel_names = read_fasta_names(panel_fasta)

    if not all_names:
        all_names = set(t1.keys()) | set(t2.keys())

    # Build rows
    rows = []
    for name in sorted(all_names):
        t1r = t1.get(name, {})
        t2r = t2.get(name, {})
        t3fr = t3_ft.get(name, {})
        t3gr = t3_gen.get(name, {})
        compr = comp.get(name, {})

        t1_pass = t1r.get("tier1_pass", "")
        t2_pass = t2r.get("tier2_pass", "")

        # Determine elimination stage
        if t1_pass == "False":
            stage_out = "tier1"
        elif t2_pass == "False":
            stage_out = "tier2"
        elif name in panel_names:
            stage_out = "SELECTED"
        elif t3fr or compr:
            stage_out = "scored"
        elif t1_pass == "True" and t2_pass == "True":
            stage_out = "passed_filters"
        else:
            stage_out = "unknown"

        def sf(d, k):
            v = d.get(k, "")
            return v if v else ""

        row = OrderedDict([
            ("name", name),
            ("n_mutations", gen_stats.get(name, {}).get("n_mutations", "")),
            ("stage_out", stage_out),
            # Tier 1
            ("tier1_pass", t1_pass),
            ("tier1_reason", sf(t1r, "tier1_reasons")),
            ("gc", sf(t1r, "gc")),
            ("orf_coverage", sf(t1r, "orf_coverage")),
            # Tier 2
            ("tier2_pass", t2_pass),
            ("tier2_pident", sf(t2r, "pident")),
            # Tier 3
            ("ll_finetuned", sf(t3fr, "mean_loglik")),
            ("ll_generic", sf(t3gr, "mean_loglik")),
            ("delta_ll", sf(compr, "delta_loglik")),
            # Composite
            ("composite_score", sf(compr, "composite_score")),
            ("composite_delta", sf(compr, "composite_delta")),
            # Selection
            ("in_panel", "yes" if name in panel_names else ""),
        ])
        rows.append(row)

    # Sort: selected first, then by stage, then by name
    stage_order = {"SELECTED": 0, "scored": 1, "passed_filters": 2, "tier2": 3, "tier1": 4, "unknown": 5}
    rows.sort(key=lambda r: (stage_order.get(r["stage_out"], 5), r["name"]))

    # Write
    outpath = os.path.join(args.outdir, "pipeline_provenance.tsv")
    fieldnames = list(rows[0].keys()) if rows else []
    with open(outpath, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    from collections import Counter
    stages = Counter(r["stage_out"] for r in rows)

    summary = {
        "total_generated": len(rows),
        "stage_counts": dict(stages),
    }
    summary_path = os.path.join(args.outdir, "pipeline_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Pipeline provenance: {len(rows)} candidates")
    for stage, count in sorted(stages.items(), key=lambda x: stage_order.get(x[0], 5)):
        print(f"  {stage:<20s} {count:>5d}")
    print(f"\n  {outpath}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
