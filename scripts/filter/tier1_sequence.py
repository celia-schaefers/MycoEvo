#!/usr/bin/env python3
"""Tier 1 filters — fast sequence-level checks (µs per candidate).

Reads a multi-FASTA of candidate gp22 nucleotide sequences and applies:
  1. Valid characters (ACGT only, no ambiguity codes)
  2. Length within tolerance of WT
  3. GC content within configured window
  4. Homopolymer run length cap

Writes PASS and FAIL FASTAs plus a TSV summary with per-candidate metrics.

Usage:
    python -I scripts/filter/tier1_sequence.py \
        --candidates data/interim/candidates.fasta \
        --config config/project.yaml \
        --outdir results/filter/tier1_sequence
"""

import argparse
import csv
import os
import re
import sys
import time
from pathlib import Path

import yaml


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def parse_fasta(path):
    """Yield (header, sequence) tuples from a FASTA file."""
    header, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line.upper())
    if header is not None:
        yield header, "".join(chunks)


def gc_fraction(seq):
    gc = seq.count("G") + seq.count("C")
    return gc / len(seq) if seq else 0.0


def max_homopolymer(seq):
    if not seq:
        return 0
    best = 1
    run = 1
    for i in range(1, len(seq)):
        if seq[i] == seq[i - 1]:
            run += 1
            if run > best:
                best = run
        else:
            run = 1
    return best


_VALID = re.compile(r"^[ACGT]+$")


def check_valid_chars(seq):
    return bool(_VALID.match(seq))


def find_orfs(seq):
    """Return list of (start, stop, length_aa) for every in-frame ORF."""
    start_codons = {"ATG"}
    stop_codons = {"TAA", "TAG", "TGA"}
    orfs = []
    for frame in range(3):
        i = frame
        orf_start = None
        while i + 2 < len(seq):
            codon = seq[i : i + 3]
            if orf_start is None:
                if codon in start_codons:
                    orf_start = i
            else:
                if codon in stop_codons:
                    aa_len = (i - orf_start) // 3
                    orfs.append((orf_start, i + 3, aa_len))
                    orf_start = None
            i += 3
    return orfs


def check_frame(seq, cfg):
    """Check reading-frame integrity.

    Returns (pass, reason, best_orf_coverage).
    """
    min_cov = cfg.get("orf_min_coverage_fraction", 0.95)

    if cfg.get("require_start_codon", True):
        if len(seq) < 3 or seq[:3] != "ATG":
            return False, "no_start_codon", 0.0

    if cfg.get("no_internal_stops", True):
        for frame in range(3):
            has_start = seq[frame : frame + 3] == "ATG"
            if not has_start:
                continue
            stops = []
            for j in range(frame, len(seq) - 2, 3):
                if seq[j : j + 3] in ("TAA", "TAG", "TGA"):
                    stops.append(j)
            if stops:
                last_stop = stops[-1]
                if last_stop < len(seq) - 3:
                    return False, "internal_stop", 0.0

    orfs = find_orfs(seq)
    if not orfs:
        return False, "no_orf", 0.0

    if cfg.get("require_single_orf", True):
        best = max(orfs, key=lambda o: o[2])
        cov = (best[1] - best[0]) / len(seq)
        if cov < min_cov:
            return False, f"orf_coverage_{cov:.3f}", cov
        return True, "ok", cov

    best = max(orfs, key=lambda o: o[2])
    cov = (best[1] - best[0]) / len(seq)
    return cov >= min_cov, "ok" if cov >= min_cov else f"orf_coverage_{cov:.3f}", cov


def run_tier1(candidates_path, config, outdir, wt_length=None):
    """Run all tier-1 checks. Returns (pass_records, fail_records, stats)."""
    os.makedirs(outdir, exist_ok=True)

    t1_seq = config["filters"]["tier1_sequence"]
    t1_frame = config["filters"]["tier1_frame"]

    # Resolve length bounds
    tol = t1_seq.get("length_tolerance_fraction", 0.10)
    if t1_seq.get("length_min_bp") and t1_seq.get("length_max_bp"):
        len_min = t1_seq["length_min_bp"]
        len_max = t1_seq["length_max_bp"]
    elif wt_length:
        len_min = int(wt_length * (1 - tol))
        len_max = int(wt_length * (1 + tol))
    else:
        len_min, len_max = 0, float("inf")

    gc_lo = t1_seq.get("gc_min_fraction", 0.0)
    gc_hi = t1_seq.get("gc_max_fraction", 1.0)
    hp_max = t1_seq.get("homopolymer_max_run", 8)

    pass_records = []
    fail_records = []
    rows = []

    for name, seq in parse_fasta(candidates_path):
        t0 = time.perf_counter_ns()

        passed = True
        reasons = []

        # 1. Valid characters
        if not check_valid_chars(seq):
            passed = False
            reasons.append("invalid_chars")

        # 2. Length
        slen = len(seq)
        if slen < len_min or slen > len_max:
            passed = False
            reasons.append(f"length_{slen}")

        # 3. GC content
        gc = gc_fraction(seq)
        if gc < gc_lo or gc > gc_hi:
            passed = False
            reasons.append(f"gc_{gc:.4f}")

        # 4. Homopolymer
        hp = max_homopolymer(seq)
        if hp > hp_max:
            passed = False
            reasons.append(f"homopolymer_{hp}")

        # 5. Frame integrity (only if chars are valid — can't check frame of garbage)
        if check_valid_chars(seq):
            frame_ok, frame_reason, orf_cov = check_frame(seq, t1_frame)
            if not frame_ok:
                passed = False
                reasons.append(frame_reason)
        else:
            orf_cov = 0.0

        elapsed_us = (time.perf_counter_ns() - t0) / 1000

        rec = {
            "name": name,
            "length": slen,
            "gc": gc,
            "homopolymer_max": hp,
            "orf_coverage": orf_cov,
            "tier1_pass": passed,
            "tier1_reasons": ";".join(reasons) if reasons else "ok",
            "tier1_time_us": f"{elapsed_us:.1f}",
        }
        rows.append(rec)
        if passed:
            pass_records.append((name, seq))
        else:
            fail_records.append((name, seq))

    # Write outputs
    pass_path = os.path.join(outdir, "tier1_pass.fasta")
    fail_path = os.path.join(outdir, "tier1_fail.fasta")
    tsv_path = os.path.join(outdir, "tier1_summary.tsv")

    def write_fasta(path, records):
        with open(path, "w") as fh:
            for name, seq in records:
                fh.write(f">{name}\n")
                for i in range(0, len(seq), 80):
                    fh.write(seq[i : i + 80] + "\n")

    write_fasta(pass_path, pass_records)
    write_fasta(fail_path, fail_records)

    fieldnames = [
        "name", "length", "gc", "homopolymer_max", "orf_coverage",
        "tier1_pass", "tier1_reasons", "tier1_time_us",
    ]
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    n_pass = len(pass_records)
    stats = {
        "total": total,
        "pass": n_pass,
        "fail": total - n_pass,
        "pass_rate": n_pass / total if total else 0,
    }
    return pass_records, fail_records, stats


def main():
    parser = argparse.ArgumentParser(description="Tier-1 sequence filters")
    parser.add_argument("--candidates", required=True, help="Input FASTA")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/filter/tier1_sequence")
    parser.add_argument("--wt-length", type=int, default=None,
                        help="WT gp22 length in bp (overrides config)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    wt_len = args.wt_length
    if wt_len is None:
        wt_len = cfg["template"].get("gp22_length_bp")

    _, _, stats = run_tier1(args.candidates, cfg, args.outdir, wt_len)

    print(f"Tier 1: {stats['pass']}/{stats['total']} pass "
          f"({stats['pass_rate']:.1%}), {stats['fail']} rejected")
    print(f"Output: {args.outdir}/")


if __name__ == "__main__":
    main()
