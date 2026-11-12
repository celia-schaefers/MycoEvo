#!/usr/bin/env python3
"""Tier 4b: Foldseek structural comparison against WT gp22.

Compares ESMFold-predicted structures of candidate proteins against the WT
gp22 structure (and optionally a set of known tail spike structures) using
Foldseek easy-search.  Reports TM-score and LDDT for each candidate.

This is a CPU-only step — Foldseek runs fast on any node.

The structural comparison serves as a proxy for host-range prediction:
published host-range predictors (PhageHostLearn, HostPhinder, iPHoP) are
trained mostly on coliphage and will not transfer to mycobacteria.  A
confident fold whose receptor-binding domain surface diverges from WT is the
strongest signal we can get computationally (PROJECT.md §4).

Reads thresholds from config/project.yaml; CLI flags override.

Outputs (all in --output-dir):
  tier4_foldseek_results.parquet   per-candidate TM-score + LDDT
  tier4_foldseek_timing.json       wall-clock timing

Usage (from repo root, inside mycoevo-bio env):
    python scripts/score/foldseek_score.py \\
        --query-dir results/score/structures/ \\
        --reference data/reference/BPs_gp22_esmfold.pdb
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "project.yaml"

log = logging.getLogger("foldseek")


# ---------------------------------------------------------------------------
# Foldseek
# ---------------------------------------------------------------------------

def run_foldseek(
    query_dir: Path,
    reference: Path,
    out_tsv: Path,
    threads: int,
    tmp_dir: Path,
) -> pd.DataFrame:
    """Run foldseek easy-search: all query PDBs against a single reference."""
    if not shutil.which("foldseek"):
        raise RuntimeError(
            "foldseek not found on PATH.  It is in env/mycoevo-bio.yml — "
            "rebuild or update the env with: sbatch slurm/00_build_envs.sbatch"
        )

    # Output columns: query, target, fident, alnlen, mismatch, gapopen,
    # qstart, qend, tstart, tend, evalue, bits, alntmscore, lddt
    fmt = "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,alntmscore,lddt"

    cmd = [
        "foldseek", "easy-search",
        str(query_dir),
        str(reference),
        str(out_tsv),
        str(tmp_dir),
        "--format-output", fmt,
        "--threads", str(threads),
        "--exhaustive-search", "1",  # small set, no indexing shortcuts
        "-e", "10",                  # lenient e-value — we want all comparisons
    ]

    log.info("running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("foldseek stderr:\n%s", result.stderr[-4000:])
        raise RuntimeError(f"foldseek exited {result.returncode}")

    if not out_tsv.exists() or out_tsv.stat().st_size == 0:
        log.warning("foldseek produced no output")
        return pd.DataFrame(columns=fmt.split(","))

    cols = fmt.split(",")
    hits = pd.read_csv(out_tsv, sep="\t", header=None, names=cols)
    log.info("foldseek returned %d alignments for %d queries",
             len(hits), hits["query"].nunique())
    return hits


def parse_results(hits: pd.DataFrame, query_dir: Path) -> pd.DataFrame:
    """Aggregate Foldseek results to one row per candidate."""
    # Strip path and extension from query names — Foldseek reports filenames
    if not hits.empty:
        hits["seq_id"] = hits["query"].apply(
            lambda q: Path(str(q)).stem
        )

    # All query PDBs, including those with no hit
    all_ids = [p.stem for p in sorted(query_dir.glob("*.pdb"))]
    results = pd.DataFrame({"seq_id": all_ids})

    if hits.empty:
        results["tmscore"] = 0.0
        results["lddt"] = 0.0
        results["fident"] = 0.0
        return results

    # Best hit per query (by TM-score)
    best = (
        hits.sort_values("alntmscore", ascending=False)
        .groupby("seq_id")
        .head(1)[["seq_id", "alntmscore", "lddt", "fident", "evalue", "bits"]]
        .rename(columns={"alntmscore": "tmscore"})
    )

    results = results.merge(best, on="seq_id", how="left")
    results["tmscore"] = results["tmscore"].fillna(0.0)
    results["lddt"] = results["lddt"].fillna(0.0)
    results["fident"] = results["fident"].fillna(0.0)

    return results


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def write_outputs(
    results: pd.DataFrame,
    timing: dict,
    out_dir: Path,
    label: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{label}_" if label else ""

    parquet_path = out_dir / f"{prefix}tier4_foldseek_results.parquet"
    results.to_parquet(parquet_path, index=False)
    log.info("wrote %s (%d rows)", parquet_path, len(results))

    timing_path = out_dir / f"{prefix}tier4_foldseek_timing.json"
    with open(timing_path, "w") as fh:
        json.dump(timing, fh, indent=2)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--query-dir", required=True, type=Path,
                   help="directory of candidate PDB files from ESMFold")
    p.add_argument("--reference", required=True, type=Path,
                   help="WT gp22 PDB structure (or a directory of reference PDBs)")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "score")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--label", default="")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tmp-dir", type=Path, default=None)
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.query_dir.exists():
        log.error("query directory not found: %s", args.query_dir)
        return 1
    if not args.reference.exists():
        log.error("reference not found: %s", args.reference)
        return 1

    n_pdbs = len(list(args.query_dir.glob("*.pdb")))
    log.info("found %d query PDBs in %s", n_pdbs, args.query_dir)
    if n_pdbs == 0:
        log.warning("no PDB files to compare")
        results = pd.DataFrame(columns=["seq_id", "tmscore", "lddt", "fident"])
        write_outputs(results, {"n_candidates": 0, "wall_s": 0}, args.output_dir, args.label)
        return 0

    tmp_dir = args.tmp_dir or Path(tempfile.mkdtemp(prefix="foldseek_"))
    out_tsv = args.output_dir / "foldseek_raw.tsv"
    args.output_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    hits = run_foldseek(args.query_dir, args.reference, out_tsv, args.threads, tmp_dir)
    search_time = time.perf_counter() - t0

    results = parse_results(hits, args.query_dir)

    timing = {
        "n_candidates": n_pdbs,
        "foldseek_search_s": round(search_time, 3),
        "per_candidate_s": round(search_time / n_pdbs, 3) if n_pdbs else 0,
    }

    write_outputs(results, timing, args.output_dir, args.label)

    # Clean up tmpdir if we created it
    if args.tmp_dir is None and tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)

    print()
    print("=" * 60)
    print("TIER 4b — Foldseek vs WT gp22")
    print("=" * 60)
    print(f"  candidates      {n_pdbs:>6}")
    if not results.empty and "tmscore" in results.columns:
        print(f"  TM-score range  {results['tmscore'].min():.3f} – {results['tmscore'].max():.3f}")
        print(f"  TM-score mean   {results['tmscore'].mean():.3f}")
        print(f"  LDDT range      {results['lddt'].min():.3f} – {results['lddt'].max():.3f}")
    print(f"  search time     {search_time:.1f} s")
    print("=" * 60)
    print()

    return 0


if __name__ == "__main__":
    sys.exit(main())
