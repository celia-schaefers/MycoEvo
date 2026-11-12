#!/usr/bin/env python3
"""Filter cascade tier 1: fast sequence-level and reading-frame checks.

Every check is a hard gate — a candidate must pass all to proceed to tier 2.
Cost is microseconds per candidate, so the full tier runs in seconds even on
thousands of sequences.  The SLURM array parallelism matters at tier 2 and
above, but tier 1 is included in the same shard task for simplicity.

Checks, in order:
  characters   — only ACGT (no ambiguity codes, gaps, or whitespace)
  length       — within the configured window around WT gp22
  gc           — GC fraction within the configured range
  homopolymer  — no single-base run exceeding the synthesis limit
  frame        — start codon, no internal stops, ORF covers ≥ threshold

Reads thresholds from config/project.yaml.  CLI flags override config values,
so the script is testable before the gp22 coordinates are filled in.

Outputs (all in --output-dir):
  tier1_results.parquet   one row per candidate, every check column
  tier1_passing.fasta     candidates that passed all checks
  tier1_funnel.json       sequential gate counts for the thesis figure
  tier1_timing.json       wall-clock seconds per check, for the scaling study

Usage (from repo root, inside mycoevo-bio):
    python scripts/filter/tier1.py --input candidates.fasta
    python scripts/filter/tier1.py --input candidates.fasta --length-min 1350 --length-max 1650
    python scripts/filter/tier1.py --input data/shard_003.fasta --label controls_wt
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from collections import OrderedDict
from pathlib import Path

import pandas as pd
import yaml
from Bio import SeqIO

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "project.yaml"

STOP_CODONS = frozenset({"TAA", "TAG", "TGA"})

log = logging.getLogger("tier1")


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

def load_thresholds(config_path: Path, cli: argparse.Namespace) -> dict:
    """Merge project.yaml thresholds with CLI overrides."""
    with open(config_path) as fh:
        cfg = yaml.safe_load(fh)

    t1_seq = cfg.get("filters", {}).get("tier1_sequence", {})
    t1_frm = cfg.get("filters", {}).get("tier1_frame", {})
    template = cfg.get("template", {})

    length_min = cli.length_min
    length_max = cli.length_max

    if length_min is None:
        length_min = t1_seq.get("length_min_bp")
    if length_max is None:
        length_max = t1_seq.get("length_max_bp")

    if length_min is None or length_max is None:
        gp22_len = template.get("gp22_length_bp")
        tol = t1_seq.get("length_tolerance_fraction", 0.10)
        if gp22_len:
            length_min = length_min or int(gp22_len * (1 - tol))
            length_max = length_max or int(gp22_len * (1 + tol))
        else:
            log.error(
                "Length thresholds are null in config and not provided on the "
                "CLI.  Either fill gp22_length_bp in project.yaml (run "
                "fetch_reference.py) or pass --length-min / --length-max."
            )
            sys.exit(1)

    return {
        "allowed_chars": set(t1_seq.get("allowed_characters", "ACGT")),
        "length_min": int(length_min),
        "length_max": int(length_max),
        "gc_min": float(t1_seq.get("gc_min_fraction", 0.60)),
        "gc_max": float(t1_seq.get("gc_max_fraction", 0.72)),
        "homopolymer_max": int(t1_seq.get("homopolymer_max_run", 8)),
        "require_start": bool(t1_frm.get("require_start_codon", True)),
        "no_internal_stops": bool(t1_frm.get("no_internal_stops", True)),
        "require_single_orf": bool(t1_frm.get("require_single_orf", True)),
        "min_orf_coverage": float(t1_frm.get("orf_min_coverage_fraction", 0.95)),
    }


# ---------------------------------------------------------------------------
# Individual checks — each returns (passed: bool, detail: dict)
# ---------------------------------------------------------------------------

def check_characters(seq: str, allowed: set[str]) -> tuple[bool, dict]:
    invalid = set(seq) - allowed
    return len(invalid) == 0, {"invalid_chars": "".join(sorted(invalid))}


def check_length(seq: str, lo: int, hi: int) -> tuple[bool, dict]:
    n = len(seq)
    return lo <= n <= hi, {"seq_len": n}


def check_gc(seq: str, gc_min: float, gc_max: float) -> tuple[bool, dict]:
    n = len(seq)
    if n == 0:
        return False, {"gc": 0.0}
    gc = (seq.count("G") + seq.count("C")) / n
    return gc_min <= gc <= gc_max, {"gc": round(gc, 6)}


def check_homopolymer(seq: str, max_run: int) -> tuple[bool, dict]:
    longest = 1
    run = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            run += 1
            if run > longest:
                longest = run
        else:
            run = 1
    if len(seq) <= 1:
        longest = len(seq)
    return longest <= max_run, {"homopolymer_max": longest}


def check_frame(
    seq: str,
    require_start: bool,
    no_internal_stops: bool,
    require_single_orf: bool,
    min_orf_coverage: float,
) -> tuple[bool, dict]:
    """Reading-frame integrity in the +1 frame."""
    n = len(seq)
    detail: dict = {}

    # Start codon
    first_codon = seq[:3] if n >= 3 else ""
    detail["start_codon"] = first_codon
    if require_start and first_codon != "ATG":
        detail["fail_reason"] = "no_start_codon"
        return False, detail

    # Scan +1 frame for stop codons
    n_full = n // 3
    stop_positions: list[int] = []
    for i in range(n_full):
        codon = seq[i * 3 : i * 3 + 3]
        if codon in STOP_CODONS:
            stop_positions.append(i)

    # Internal stops = any stop before the last full codon
    internal = [p for p in stop_positions if p < n_full - 1]
    detail["n_internal_stops"] = len(internal)

    if no_internal_stops and internal:
        detail["fail_reason"] = "internal_stops"
        return False, detail

    # ORF coverage: length of the uninterrupted coding stretch from position 0
    if stop_positions:
        first_stop = stop_positions[0]
        orf_bp = first_stop * 3
    else:
        orf_bp = n_full * 3

    coverage = orf_bp / n if n > 0 else 0.0
    detail["orf_coverage"] = round(coverage, 4)

    if require_single_orf and coverage < min_orf_coverage:
        detail["fail_reason"] = "low_orf_coverage"
        return False, detail

    # Remainder bases (not forming a full codon)
    detail["remainder_bp"] = n % 3

    return True, detail


# ---------------------------------------------------------------------------
# Cascade runner
# ---------------------------------------------------------------------------

CHECK_ORDER = ["characters", "length", "gc", "homopolymer", "frame"]


def run_tier1(records: list, thresholds: dict) -> tuple[pd.DataFrame, dict, dict]:
    """Run all tier 1 checks on every candidate.

    Returns (results_df, funnel_dict, timing_dict).
    All checks run on every candidate so we get both sequential funnel counts
    and independent failure rates.
    """
    rows: list[dict] = []
    check_times: dict[str, float] = {name: 0.0 for name in CHECK_ORDER}

    for rec in records:
        seq = str(rec.seq).upper()
        row: dict = {"seq_id": rec.id, "description": rec.description}

        t0 = time.perf_counter()
        passed, detail = check_characters(seq, thresholds["allowed_chars"])
        check_times["characters"] += time.perf_counter() - t0
        row["pass_characters"] = passed
        row.update(detail)

        t0 = time.perf_counter()
        passed, detail = check_length(seq, thresholds["length_min"], thresholds["length_max"])
        check_times["length"] += time.perf_counter() - t0
        row["pass_length"] = passed
        row.update(detail)

        t0 = time.perf_counter()
        passed, detail = check_gc(seq, thresholds["gc_min"], thresholds["gc_max"])
        check_times["gc"] += time.perf_counter() - t0
        row["pass_gc"] = passed
        row.update(detail)

        t0 = time.perf_counter()
        passed, detail = check_homopolymer(seq, thresholds["homopolymer_max"])
        check_times["homopolymer"] += time.perf_counter() - t0
        row["pass_homopolymer"] = passed
        row.update(detail)

        t0 = time.perf_counter()
        passed, detail = check_frame(
            seq,
            thresholds["require_start"],
            thresholds["no_internal_stops"],
            thresholds["require_single_orf"],
            thresholds["min_orf_coverage"],
        )
        check_times["frame"] += time.perf_counter() - t0
        row["pass_frame"] = passed
        row.update(detail)

        row["pass_tier1"] = all(
            row[f"pass_{name}"] for name in CHECK_ORDER
        )
        rows.append(row)

    df = pd.DataFrame(rows)

    # Sequential funnel: each gate operates on candidates that passed all
    # previous gates.
    funnel = OrderedDict()
    funnel["input"] = len(df)
    surviving = pd.Series(True, index=df.index)
    for name in CHECK_ORDER:
        surviving = surviving & df[f"pass_{name}"]
        funnel[name] = int(surviving.sum())
    funnel["pass_tier1"] = int(df["pass_tier1"].sum())

    return df, dict(funnel), check_times


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def write_outputs(
    df: pd.DataFrame,
    records: list,
    funnel: dict,
    timing: dict,
    thresholds: dict,
    out_dir: Path,
    label: str,
) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = f"{label}_" if label else ""

    # Results parquet
    parquet_path = out_dir / f"{prefix}tier1_results.parquet"
    df.to_parquet(parquet_path, index=False)
    log.info("wrote %s (%d rows)", parquet_path, len(df))

    # Passing FASTA
    passing_ids = set(df.loc[df["pass_tier1"], "seq_id"])
    fasta_path = out_dir / f"{prefix}tier1_passing.fasta"
    n_written = 0
    with open(fasta_path, "w") as fh:
        for rec in records:
            if rec.id in passing_ids:
                fh.write(f">{rec.description}\n{str(rec.seq)}\n")
                n_written += 1
    log.info("wrote %s (%d / %d passing)", fasta_path, n_written, len(records))

    # Funnel JSON
    funnel_path = out_dir / f"{prefix}tier1_funnel.json"
    funnel_out = {"thresholds": {k: v if not isinstance(v, set) else sorted(v) for k, v in thresholds.items()}, "funnel": funnel}
    with open(funnel_path, "w") as fh:
        json.dump(funnel_out, fh, indent=2, default=str)
    log.info("wrote %s", funnel_path)

    # Timing JSON
    n = len(df)
    timing_path = out_dir / f"{prefix}tier1_timing.json"
    timing_out = {
        "n_candidates": n,
        "checks": {
            name: {
                "wall_s": round(t, 6),
                "per_candidate_us": round(t / n * 1e6, 2) if n else 0,
            }
            for name, t in timing.items()
        },
        "total_wall_s": round(sum(timing.values()), 6),
    }
    with open(timing_path, "w") as fh:
        json.dump(timing_out, fh, indent=2)
    log.info("wrote %s", timing_path)


def print_funnel(funnel: dict, timing: dict, n: int) -> None:
    print()
    print("=" * 60)
    print("TIER 1 FUNNEL")
    print("=" * 60)
    prev = funnel["input"]
    for gate, count in funnel.items():
        if gate == "input":
            print(f"  {'input':<20} {count:>7}")
            continue
        dropped = prev - count
        pct = 100 * count / funnel["input"] if funnel["input"] else 0
        t = timing.get(gate, 0)
        print(f"  {gate:<20} {count:>7}  ({pct:5.1f}%)  -{dropped:<5}  {t*1e3:.1f} ms")
        prev = count
    total = sum(timing.values())
    print(f"  {'total time':<20} {'':>7}  {'':>8}  {'':>6}  {total*1e3:.1f} ms")
    if n:
        print(f"  {'per candidate':<20} {'':>7}  {'':>8}  {'':>6}  {total/n*1e6:.1f} µs")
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
    p.add_argument("--input", required=True, type=Path, help="candidate FASTA")
    p.add_argument("--output-dir", type=Path, default=REPO_ROOT / "results" / "filter")
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    p.add_argument("--label", default="", help="prefix for output files (e.g. shard id or control set name)")
    p.add_argument("--length-min", type=int, default=None, help="override config length_min_bp")
    p.add_argument("--length-max", type=int, default=None, help="override config length_max_bp")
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
    log.info("thresholds: length %d–%d bp, GC %.2f–%.2f, homopolymer ≤%d, ORF coverage ≥%.2f",
             thresholds["length_min"], thresholds["length_max"],
             thresholds["gc_min"], thresholds["gc_max"],
             thresholds["homopolymer_max"], thresholds["min_orf_coverage"])

    records = list(SeqIO.parse(args.input, "fasta"))
    log.info("loaded %d candidates from %s", len(records), args.input)

    if not records:
        log.warning("no records in input — writing empty outputs")

    df, funnel, timing = run_tier1(records, thresholds)
    write_outputs(df, records, funnel, timing, thresholds, args.output_dir, args.label)
    print_funnel(funnel, timing, len(records))

    return 0


if __name__ == "__main__":
    sys.exit(main())
