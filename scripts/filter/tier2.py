#!/usr/bin/env python3
"""Filter cascade tier 2: annotation-based checks via MMseqs2.

Translates tier-1-passing DNA candidates to protein, searches them against a
reference database of phage tail spike / receptor-binding proteins, and keeps
only candidates with a significant hit.  Cost: seconds per candidate.

The reference DB is built once from known tail spike sequences (WT gp22 plus
homologs from the phage protein universe).  Candidates that produce no hit
above the identity/coverage thresholds, or whose best hit is not annotated as
a tail spike / minor tail protein, are dropped.

Tropism check (optional): if a tropism-keyword list is provided, the best-hit
annotation must contain at least one keyword.  This is a weak filter — the
thesis should state that host-range prediction from annotation alone is not
reliable for mycobacteriophage (PROJECT.md §4).

Reads thresholds from config/project.yaml; CLI flags override.

Outputs (all in --output-dir):
  tier2_results.parquet   one row per candidate with hit details
  tier2_passing.fasta     DNA sequences of candidates that passed (for tier 3)
  tier2_passing.faa       protein translations of passing candidates
  tier2_funnel.json       gate counts
  tier2_timing.json       wall-clock timing

Prerequisites:
  - Tier 1 must have run (this script reads tier1_passing.fasta)
  - A reference MMseqs2 database must exist at --ref-db

Usage (from repo root, inside mycoevo-bio):
    python scripts/filter/tier2.py \\
        --input results/filter/tier1_passing.fasta \\
        --ref-db data/reference/tailspike_db/tailspike_db \\
        --output-dir results/filter/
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
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import yaml
from Bio import SeqIO
from Bio.Seq import Seq

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "project.yaml"

log = logging.getLogger("tier2")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_thresholds(config_path: Path, cli: argparse.Namespace) -> dict:
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    t2 = cfg.get("filters", {}).get("tier2_annotation", {})

    return {
        "min_identity": cli.min_identity if cli.min_identity is not None else float(t2.get("min_identity", 0.30)),
        "min_coverage": cli.min_coverage if cli.min_coverage is not None else float(t2.get("min_coverage", 0.50)),
        "require_tailspike": bool(t2.get("require_tailspike_hit", True)),
        "tailspike_keywords": [
            "tail spike", "tailspike", "tail fiber", "receptor binding",
            "receptor-binding", "minor tail protein", "host specificity",
            "baseplate", "gp22",
        ],
    }


# ---------------------------------------------------------------------------
# Translation
# ---------------------------------------------------------------------------

def translate_candidates(input_fasta: Path, out_faa: Path) -> dict[str, str]:
    """Translate DNA → protein in the +1 frame, write protein FASTA.

    Returns a dict mapping seq_id → protein sequence.  Candidates that passed
    tier 1 should already be in a valid reading frame, but we translate
    defensively (to first stop or end of sequence).
    """
    translations: dict[str, str] = {}
    with open(out_faa, "w") as fh:
        for rec in SeqIO.parse(input_fasta, "fasta"):
            dna = str(rec.seq).upper()
            # Translate to first stop; if no stop, translate everything
            protein = str(Seq(dna).translate(to_stop=True))
            if not protein:
                protein = str(Seq(dna).translate())
                protein = protein.rstrip("*")
            translations[rec.id] = protein
            fh.write(f">{rec.id}\n{protein}\n")
    return translations


# ---------------------------------------------------------------------------
# MMseqs2
# ---------------------------------------------------------------------------

def run_mmseqs_search(
    query_faa: Path,
    ref_db: Path,
    out_tsv: Path,
    min_identity: float,
    min_coverage: float,
    threads: int,
    tmp_dir: Path,
) -> pd.DataFrame:
    """Run MMseqs2 easy-search and parse the output."""
    if not shutil.which("mmseqs"):
        raise RuntimeError(
            "mmseqs not found on PATH.  It is in env/mycoevo-bio.yml — rebuild "
            "or update the env with: sbatch slurm/00_build_envs.sbatch"
        )

    # Output format: query, target, identity, alignment length, mismatches,
    # gap opens, query start, query end, target start, target end, evalue,
    # bit score, query coverage, target coverage, target description
    fmt = "query,target,fident,alnlen,mismatch,gapopen,qstart,qend,tstart,tend,evalue,bits,qcov,tcov,tseq"

    cmd = [
        "mmseqs", "easy-search",
        str(query_faa),
        str(ref_db),
        str(out_tsv),
        str(tmp_dir),
        "--min-seq-id", str(min_identity),
        "-c", str(min_coverage),
        "--cov-mode", "0",         # bidirectional coverage
        "--threads", str(threads),
        "--format-output", fmt,
        "-e", "1e-3",
        "--max-seqs", "5",         # keep top 5 hits per query
    ]

    log.info("running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("mmseqs stderr:\n%s", result.stderr[-4000:])
        raise RuntimeError(f"mmseqs exited {result.returncode}")

    if not out_tsv.exists() or out_tsv.stat().st_size == 0:
        log.warning("mmseqs produced no hits")
        return pd.DataFrame(columns=["query", "target", "fident", "evalue", "bits", "qcov", "tcov"])

    cols = fmt.split(",")
    hits = pd.read_csv(out_tsv, sep="\t", header=None, names=cols)
    log.info("mmseqs returned %d hits for %d queries", len(hits), hits["query"].nunique())
    return hits


def best_hits(hits: pd.DataFrame) -> pd.DataFrame:
    """Keep only the best hit (by bit score) per query."""
    if hits.empty:
        return hits
    return hits.sort_values("bits", ascending=False).groupby("query").head(1).reset_index(drop=True)


# ---------------------------------------------------------------------------
# Annotation filter
# ---------------------------------------------------------------------------

def check_tailspike_annotation(target_desc: str, keywords: list[str]) -> bool:
    """True if any keyword appears in the target description."""
    desc_lower = (target_desc or "").lower()
    return any(kw.lower() in desc_lower for kw in keywords)


def filter_hits(
    hits: pd.DataFrame,
    thresholds: dict,
    candidate_ids: set[str],
) -> pd.DataFrame:
    """Apply identity, coverage, and annotation filters to best hits."""
    top = best_hits(hits)

    # Start from all candidates — those with no hit at all fail
    results = pd.DataFrame({"seq_id": sorted(candidate_ids)})

    if top.empty:
        results["has_hit"] = False
        results["pass_identity"] = False
        results["pass_coverage"] = False
        results["pass_annotation"] = False
        results["pass_tier2"] = False
        return results

    top = top.rename(columns={"query": "seq_id"})
    results = results.merge(top, on="seq_id", how="left")

    results["has_hit"] = results["bits"].notna()
    results["pass_identity"] = results["fident"].fillna(0) >= thresholds["min_identity"]
    results["pass_coverage"] = results["qcov"].fillna(0) >= thresholds["min_coverage"]

    if thresholds["require_tailspike"]:
        results["pass_annotation"] = results["target"].fillna("").apply(
            lambda t: check_tailspike_annotation(str(t), thresholds["tailspike_keywords"])
        )
    else:
        results["pass_annotation"] = True

    results["pass_tier2"] = (
        results["has_hit"]
        & results["pass_identity"]
        & results["pass_coverage"]
        & results["pass_annotation"]
    )

    return results


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def write_outputs(
    results: pd.DataFrame,
    input_fasta: Path,
    translations: dict[str, str],
    funnel: dict,
    timing: dict,
    thresholds: dict,
    out_dir: Path,
    label: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{label}_" if label else ""

    parquet_path = out_dir / f"{prefix}tier2_results.parquet"
    results.to_parquet(parquet_path, index=False)
    log.info("wrote %s (%d rows)", parquet_path, len(results))

    passing_ids = set(results.loc[results["pass_tier2"], "seq_id"])

    # Passing DNA FASTA
    dna_path = out_dir / f"{prefix}tier2_passing.fasta"
    n_dna = 0
    with open(dna_path, "w") as fh:
        for rec in SeqIO.parse(input_fasta, "fasta"):
            if rec.id in passing_ids:
                fh.write(f">{rec.description}\n{str(rec.seq)}\n")
                n_dna += 1
    log.info("wrote %s (%d passing)", dna_path, n_dna)

    # Passing protein FASTA
    faa_path = out_dir / f"{prefix}tier2_passing.faa"
    with open(faa_path, "w") as fh:
        for sid in sorted(passing_ids):
            if sid in translations:
                fh.write(f">{sid}\n{translations[sid]}\n")
    log.info("wrote %s", faa_path)

    funnel_path = out_dir / f"{prefix}tier2_funnel.json"
    with open(funnel_path, "w") as fh:
        json.dump({"thresholds": thresholds, "funnel": funnel}, fh, indent=2, default=str)

    timing_path = out_dir / f"{prefix}tier2_timing.json"
    with open(timing_path, "w") as fh:
        json.dump(timing, fh, indent=2)


def print_funnel(funnel: dict) -> None:
    print()
    print("=" * 60)
    print("TIER 2 FUNNEL")
    print("=" * 60)
    for gate, count in funnel.items():
        print(f"  {gate:<20} {count:>7}")
    print("=" * 60)
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--input", required=True, type=Path, help="tier1-passing FASTA (DNA)")
    p.add_argument("--ref-db", required=True, type=Path, help="MMseqs2 reference DB path (without extension)")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "filter")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--label", default="")
    p.add_argument("--min-identity", type=float, default=None)
    p.add_argument("--min-coverage", type=float, default=None)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--tmp-dir", type=Path, default=None, help="scratch for MMseqs2 (default: auto tmpdir)")
    p.add_argument("-v", "--verbose", action="store_true")
    return p.parse_args()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.input.exists():
        log.error("input not found: %s", args.input)
        return 1

    thresholds = load_thresholds(args.config, args)
    log.info("thresholds: identity ≥%.2f, coverage ≥%.2f, require tailspike: %s",
             thresholds["min_identity"], thresholds["min_coverage"], thresholds["require_tailspike"])

    timing: dict[str, float] = {}

    # Translate DNA → protein
    t0 = time.perf_counter()
    query_dir = args.output_dir / "tier2_work"
    query_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{args.label}_" if args.label else ""
    query_faa = query_dir / f"{prefix}query.faa"
    translations = translate_candidates(args.input, query_faa)
    timing["translate_s"] = round(time.perf_counter() - t0, 4)
    log.info("translated %d candidates", len(translations))

    if not translations:
        log.warning("no candidates to search")
        funnel = OrderedDict(input=0, has_hit=0, pass_identity=0, pass_coverage=0, pass_annotation=0, pass_tier2=0)
        results = pd.DataFrame()
        write_outputs(results, args.input, translations, funnel, timing, thresholds, args.output_dir, args.label)
        print_funnel(funnel)
        return 0

    # MMseqs2 search
    tmp_root = args.tmp_dir or Path(tempfile.mkdtemp(prefix="tier2_mmseqs_"))
    mmseqs_out = query_dir / f"{prefix}mmseqs_hits.tsv"

    t0 = time.perf_counter()
    hits = run_mmseqs_search(
        query_faa, args.ref_db, mmseqs_out,
        thresholds["min_identity"], thresholds["min_coverage"],
        args.threads, tmp_root,
    )
    timing["mmseqs_search_s"] = round(time.perf_counter() - t0, 4)

    # Filter
    t0 = time.perf_counter()
    candidate_ids = set(translations.keys())
    results = filter_hits(hits, thresholds, candidate_ids)
    timing["filter_s"] = round(time.perf_counter() - t0, 4)

    n = len(results)
    timing["n_candidates"] = n
    timing["total_s"] = round(sum(v for v in timing.values() if isinstance(v, float)), 4)

    funnel = OrderedDict()
    funnel["input"] = n
    funnel["has_hit"] = int(results["has_hit"].sum()) if "has_hit" in results.columns else 0
    funnel["pass_identity"] = int(results["pass_identity"].sum()) if "pass_identity" in results.columns else 0
    funnel["pass_coverage"] = int(results["pass_coverage"].sum()) if "pass_coverage" in results.columns else 0
    funnel["pass_annotation"] = int(results["pass_annotation"].sum()) if "pass_annotation" in results.columns else 0
    funnel["pass_tier2"] = int(results["pass_tier2"].sum()) if "pass_tier2" in results.columns else 0

    write_outputs(results, args.input, translations, funnel, timing, thresholds, args.output_dir, args.label)
    print_funnel(funnel)

    # Clean up MMseqs2 tmpdir if we created it
    if args.tmp_dir is None and tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
