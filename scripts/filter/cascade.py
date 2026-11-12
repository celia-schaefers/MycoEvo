#!/usr/bin/env python3
"""Cascade orchestrator — runs tiers 1-4 in sequence and reports the funnel.

This is the main entry point for the filter cascade. It chains:
  Tier 1 (µs)  → sequence checks
  Tier 2 (s)   → annotation (MMseqs2)
  Tier 3 (GPU) → log-likelihood scoring
  Tier 4 (GPU) → structure prediction + Foldseek

Each tier reads the previous tier's PASS output. The funnel table — candidates
entering and surviving each gate — goes in the thesis.

For the APSC 424 scaling study, run tiers 1-2 as a SLURM array over candidate
shards on kuro; see slurm/03_cascade_cpu.sbatch.

Usage:
    python -I scripts/filter/cascade.py \
        --candidates data/interim/candidates.fasta \
        --config config/project.yaml \
        --outdir results/filter \
        [--tiers 1,2]            # run only CPU tiers
        [--ref-db path]          # for tier 2
        [--wt-pdb path]          # for tier 4 Foldseek
        [--device cuda]          # for tiers 3-4
"""

import argparse
import csv
import json
import os
import sys
import time

import yaml

# Add parent dirs so tier scripts can be imported
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "score"))


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def run_cascade(candidates_path, config, outdir, tiers=None,
                ref_db=None, wt_pdb=None, device="cuda",
                model_name="evo2-1b", precision="bf16", threads=4):
    """Run the filter cascade. Returns funnel table and per-tier stats."""
    os.makedirs(outdir, exist_ok=True)

    if tiers is None:
        tiers = [1, 2, 3, 4]

    funnel = []
    current_input = candidates_path
    t_total_start = time.time()

    # Count input
    from tier1_sequence import parse_fasta
    input_count = sum(1 for _ in parse_fasta(candidates_path))
    funnel.append({"stage": "input", "count": input_count, "pass_rate": 1.0, "time_s": 0})

    # --- Tier 1: sequence checks ---
    if 1 in tiers:
        from tier1_sequence import run_tier1

        t0 = time.time()
        wt_len = config["template"].get("gp22_length_bp")
        tier1_dir = os.path.join(outdir, "tier1_sequence")
        pass_recs, _, stats = run_tier1(current_input, config, tier1_dir, wt_len)
        elapsed = time.time() - t0

        funnel.append({
            "stage": "tier1_sequence",
            "count": stats["pass"],
            "rejected": stats["fail"],
            "pass_rate": stats["pass_rate"],
            "time_s": elapsed,
        })
        current_input = os.path.join(tier1_dir, "tier1_pass.fasta")
        print(f"Tier 1: {stats['pass']}/{stats['total']} pass ({elapsed:.1f}s)")

    # --- Tier 2: annotation ---
    if 2 in tiers:
        if ref_db is None:
            print("Tier 2 skipped: --ref-db not provided", file=sys.stderr)
        else:
            from tier2_annotation import run_tier2

            t0 = time.time()
            tier2_dir = os.path.join(outdir, "tier2_annotation")
            pass_recs, _, stats = run_tier2(
                current_input, ref_db, config, tier2_dir, threads,
            )
            elapsed = time.time() - t0

            funnel.append({
                "stage": "tier2_annotation",
                "count": stats["pass"],
                "rejected": stats["fail"],
                "pass_rate": stats["pass_rate"],
                "time_s": elapsed,
            })
            current_input = os.path.join(tier2_dir, "tier2_pass.fasta")
            print(f"Tier 2: {stats['pass']}/{stats['total']} pass ({elapsed:.1f}s)")

    # --- Tier 3: log-likelihood ---
    if 3 in tiers:
        from loglikelihood import run_scoring

        t0 = time.time()
        tier3_dir = os.path.join(outdir, "..", "score", "loglikelihood")
        rows, stats = run_scoring(
            current_input, model_name, config, tier3_dir, device, precision,
        )
        elapsed = time.time() - t0

        # Apply percentile threshold from config if set
        threshold = config["filters"]["tier3_likelihood"].get("min_loglik_percentile")
        if threshold is not None and rows:
            scores = sorted(float(r["mean_loglik"]) for r in rows)
            cutoff_idx = int(len(scores) * (1 - threshold / 100))
            cutoff = scores[cutoff_idx] if cutoff_idx < len(scores) else scores[-1]
            n_pass = sum(1 for r in rows if float(r["mean_loglik"]) >= cutoff)
        else:
            n_pass = len(rows)

        funnel.append({
            "stage": "tier3_likelihood",
            "count": n_pass,
            "scored": len(rows),
            "time_s": elapsed,
        })
        print(f"Tier 3: scored {len(rows)} candidates ({elapsed:.1f}s)")

    # --- Tier 4: structure ---
    if 4 in tiers:
        from structure import run_tier4

        t0 = time.time()
        tier4_dir = os.path.join(outdir, "..", "score", "structure")
        rows, stats = run_tier4(current_input, wt_pdb, config, tier4_dir, device)
        elapsed = time.time() - t0

        funnel.append({
            "stage": "tier4_structure",
            "count": stats["plddt_pass"],
            "rejected": stats["plddt_fail"],
            "time_s": elapsed,
        })
        print(f"Tier 4: {stats['plddt_pass']}/{stats['total']} pass pLDDT ({elapsed:.1f}s)")

    total_time = time.time() - t_total_start

    # Write funnel table
    funnel_path = os.path.join(outdir, "funnel.tsv")
    fieldnames = ["stage", "count", "rejected", "pass_rate", "scored", "time_s"]
    with open(funnel_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t",
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(funnel)

    summary = {
        "tiers_run": tiers,
        "input_count": input_count,
        "funnel": funnel,
        "total_time_s": total_time,
    }
    summary_path = os.path.join(outdir, "cascade_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    return funnel, summary


def main():
    parser = argparse.ArgumentParser(description="Filter cascade orchestrator")
    parser.add_argument("--candidates", required=True, help="Input FASTA")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/filter")
    parser.add_argument("--tiers", default="1,2,3,4",
                        help="Comma-separated tier numbers to run")
    parser.add_argument("--ref-db", default=None, help="MMseqs2 DB for tier 2")
    parser.add_argument("--wt-pdb", default=None, help="WT gp22 PDB for tier 4")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", default="evo2-1b", help="Model for tier 3")
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--threads", type=int, default=4, help="Threads for MMseqs2")
    args = parser.parse_args()

    cfg = load_config(args.config)
    tiers = [int(t) for t in args.tiers.split(",")]

    funnel, summary = run_cascade(
        args.candidates, cfg, args.outdir, tiers,
        args.ref_db, args.wt_pdb, args.device, args.model, args.precision,
        args.threads,
    )

    print(f"\n{'=' * 50}")
    print("FUNNEL SUMMARY")
    print(f"{'=' * 50}")
    for stage in funnel:
        name = stage["stage"]
        count = stage["count"]
        t = stage.get("time_s", 0)
        print(f"  {name:25s}  {count:>6d}  ({t:.1f}s)")
    print(f"  {'total time':25s}  {summary['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
