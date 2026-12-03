#!/usr/bin/env python3
"""Stage 5 — diversity selection for wet-lab synthesis panel.

Applies pre-filters and greedy MaxMin selection to build a diverse, viable
panel of gp22 variants. Criteria adapted from the Evo 2 phage design pipeline
(Mendez-Mancilla et al., bioRxiv 2025.09.12.675911):

  Pre-filters (hard gates):
    - ORF integrity: translation yields full-length protein without internal stops
    - AA identity to WT: must differ from wild-type (≥1 AA change)
    - GC content: within configured bounds (default: 60-72% per project.yaml)

  Diversity selection (MaxMin greedy):
    1. Seed = highest-scoring eligible candidate
    2. Iteratively add the candidate maximizing minimum AA distance to the
       already-selected set
    3. Stop at panel_size or when no eligible candidates remain

  Outputs:
    panel.fasta             NT sequences of selected variants
    panel_aa.fasta          AA sequences of selected variants
    panel_stats.tsv         Per-candidate metrics (rank, scores, distances)
    selection_summary.json  Panel-level diversity statistics
    wt_comparison.tsv       Per-candidate identity to WT (NT and AA)
    pairwise_distances.tsv  Full pairwise AA distance matrix for the panel

Usage:
    python -I scripts/select/diversity_select.py \\
        --candidates results/filter/tier2_controls/tier2_pass.fasta \\
        --scores results/score/composite_controls/composite_scores.tsv \\
        --wt-fasta data/reference/controls/controls.fasta \\
        --wt-name WT_gp22 \\
        --config config/project.yaml \\
        --outdir results/selection
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]

CODON_TABLE = {
    "TTT": "F", "TTC": "F", "TTA": "L", "TTG": "L",
    "CTT": "L", "CTC": "L", "CTA": "L", "CTG": "L",
    "ATT": "I", "ATC": "I", "ATA": "I", "ATG": "M",
    "GTT": "V", "GTC": "V", "GTA": "V", "GTG": "V",
    "TCT": "S", "TCC": "S", "TCA": "S", "TCG": "S",
    "CCT": "P", "CCC": "P", "CCA": "P", "CCG": "P",
    "ACT": "T", "ACC": "T", "ACA": "T", "ACG": "T",
    "GCT": "A", "GCC": "A", "GCA": "A", "GCG": "A",
    "TAT": "Y", "TAC": "Y", "TAA": "*", "TAG": "*",
    "CAT": "H", "CAC": "H", "CAA": "Q", "CAG": "Q",
    "AAT": "N", "AAC": "N", "AAA": "K", "AAG": "K",
    "GAT": "D", "GAC": "D", "GAA": "E", "GAG": "E",
    "TGT": "C", "TGC": "C", "TGA": "*", "TGG": "W",
    "CGT": "R", "CGC": "R", "CGA": "R", "CGG": "R",
    "AGT": "S", "AGC": "S", "AGA": "R", "AGG": "R",
    "GGT": "G", "GGC": "G", "GGA": "G", "GGG": "G",
}


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def parse_fasta(path):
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


def translate(nuc_seq, frame=0):
    prot = []
    seq = nuc_seq.upper()
    for i in range(frame, len(seq) - 2, 3):
        codon = seq[i : i + 3]
        aa = CODON_TABLE.get(codon, "X")
        if aa == "*":
            break
        prot.append(aa)
    return "".join(prot)


def gc_fraction(seq):
    if not seq:
        return 0.0
    gc = sum(1 for c in seq.upper() if c in "GC")
    return gc / len(seq)


def nt_identity(seq_a, seq_b):
    if not seq_a or not seq_b:
        return 0.0
    min_len = min(len(seq_a), len(seq_b))
    max_len = max(len(seq_a), len(seq_b))
    matches = sum(1 for i in range(min_len) if seq_a[i] == seq_b[i])
    return matches / max_len


def aa_identity(seq_a, seq_b):
    if not seq_a or not seq_b:
        return 0.0
    min_len = min(len(seq_a), len(seq_b))
    max_len = max(len(seq_a), len(seq_b))
    matches = sum(1 for i in range(min_len) if seq_a[i] == seq_b[i])
    return matches / max_len


def aa_distance(seq_a, seq_b):
    return 1.0 - aa_identity(seq_a, seq_b)


def count_aa_mutations(seq_a, seq_b):
    """Count mismatched positions + length difference."""
    min_len = min(len(seq_a), len(seq_b))
    mismatches = sum(1 for i in range(min_len) if seq_a[i] != seq_b[i])
    return mismatches + abs(len(seq_a) - len(seq_b))


def load_scores(tsv_path, score_col):
    scores = {}
    if not os.path.exists(tsv_path):
        return scores
    with open(tsv_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            try:
                scores[row["name"]] = float(row[score_col])
            except (ValueError, KeyError):
                continue
    return scores


def load_composite_scores(tsv_path):
    """Load full composite scores table."""
    rows = {}
    if not os.path.exists(tsv_path):
        return rows
    with open(tsv_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            rows[row["name"]] = row
    return rows


# ── Pre-filters ────────────────────────────────────────────────────────────

def check_orf_integrity(aa_seq, wt_aa_len, min_coverage=0.95):
    """Check that translation covers expected length without truncation."""
    if not aa_seq:
        return False, "empty_translation"
    if "X" in aa_seq:
        return False, "ambiguous_codons"
    coverage = len(aa_seq) / wt_aa_len if wt_aa_len > 0 else 0
    if coverage < min_coverage:
        return False, f"orf_coverage_{coverage:.3f}"
    return True, "ok"


def prefilter_candidates(nuc_records, wt_nuc, wt_aa, config):
    """Apply hard gates before diversity selection.

    Returns (passed, failed) as lists of (name, reason).
    """
    sel_cfg = config.get("selection", {})
    filt_cfg = config.get("filters", {})

    gc_min = filt_cfg.get("tier1_sequence", {}).get("gc_min_fraction", 0.60)
    gc_max = filt_cfg.get("tier1_sequence", {}).get("gc_max_fraction", 0.72)
    orf_min_cov = filt_cfg.get("tier1_frame", {}).get("orf_min_coverage_fraction", 0.95)
    wt_aa_len = len(wt_aa) if wt_aa else 0

    max_aa_identity_to_wt = sel_cfg.get("max_aa_identity_to_wt", 1.0)

    passed, failed = [], []
    for name, nuc_seq in nuc_records:
        aa_seq = translate(nuc_seq)

        # GC content
        gc = gc_fraction(nuc_seq)
        if gc < gc_min or gc > gc_max:
            failed.append((name, f"gc_{gc:.4f}"))
            continue

        # ORF integrity
        orf_ok, orf_reason = check_orf_integrity(aa_seq, wt_aa_len, orf_min_cov)
        if not orf_ok:
            failed.append((name, orf_reason))
            continue

        # AA identity to WT (must have at least 1 mutation if threshold < 1.0)
        if wt_aa and max_aa_identity_to_wt < 1.0:
            ident = aa_identity(aa_seq, wt_aa)
            if ident > max_aa_identity_to_wt:
                failed.append((name, f"too_similar_to_wt_{ident:.4f}"))
                continue

        passed.append(name)

    return passed, failed


# ── Greedy MaxMin selection ────────────────────────────────────────────────

def greedy_maxmin_select(candidates, aa_seqs, viability_scores,
                         panel_size, score_floor):
    eligible = [
        c for c in candidates
        if c in aa_seqs and viability_scores.get(c, float("-inf")) >= score_floor
    ]

    if not eligible:
        return []

    seed = max(eligible, key=lambda c: viability_scores.get(c, 0))
    selected = [seed]
    remaining = set(eligible) - {seed}

    dist_cache = {}
    def get_dist(a, b):
        key = (min(a, b), max(a, b))
        if key not in dist_cache:
            dist_cache[key] = aa_distance(aa_seqs[a], aa_seqs[b])
        return dist_cache[key]

    while len(selected) < panel_size and remaining:
        best_cand = None
        best_min_dist = -1

        for cand in remaining:
            min_dist = min(get_dist(cand, s) for s in selected)
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_cand = cand

        if best_cand is None:
            break

        selected.append(best_cand)
        remaining.discard(best_cand)

    return selected


# ── Main pipeline ──────────────────────────────────────────────────────────

def run_selection(candidates_path, scores_path, wt_fasta, wt_name,
                  config, outdir, score_col="composite_score",
                  strata_boundaries=None):
    os.makedirs(outdir, exist_ok=True)

    sel_cfg = config.get("selection", {})
    panel_size = sel_cfg.get("panel_size", 24)
    score_floor = sel_cfg.get("viability_score_floor")
    if score_floor is None:
        score_floor = float("-inf")

    # Load WT
    wt_nuc, wt_aa = "", ""
    if wt_fasta:
        for name, seq in parse_fasta(wt_fasta):
            if name == wt_name:
                wt_nuc = seq
                wt_aa = translate(seq)
                break
    if not wt_aa:
        print(f"WARNING: WT sequence '{wt_name}' not found in {wt_fasta}")

    # Load candidates
    nuc_records = list(parse_fasta(candidates_path))
    nuc_by_name = {name: seq for name, seq in nuc_records}
    aa_seqs = {name: translate(seq) for name, seq in nuc_records}

    print(f"Loaded {len(nuc_records)} candidates")
    if wt_aa:
        print(f"WT reference: {wt_name} ({len(wt_aa)} aa, {len(wt_nuc)} bp)")

    # Pre-filter
    passed, failed = prefilter_candidates(nuc_records, wt_nuc, wt_aa, config)
    print(f"Pre-filter: {len(passed)} passed, {len(failed)} failed")
    for name, reason in failed:
        print(f"  FAIL {name}: {reason}")

    # Load scores
    all_scores = {}
    if scores_path and os.path.exists(scores_path):
        composite_rows = load_composite_scores(scores_path)
        for name, row in composite_rows.items():
            try:
                all_scores[name] = float(row.get(score_col, 0))
            except (ValueError, TypeError):
                all_scores[name] = 0.0
        print(f"Loaded scores for {len(all_scores)} candidates (column: {score_col})")
    else:
        for name in passed:
            all_scores[name] = 0.0
        print("No scores provided — selecting by diversity only")

    # Select — stratified or global
    if strata_boundaries and wt_aa:
        boundaries = sorted(strata_boundaries)
        bins = [0] + boundaries + [float("inf")]
        n_strata = len(bins) - 1
        slots_per = panel_size // n_strata
        remainder = panel_size % n_strata

        aa_mut_counts = {}
        for name in passed:
            aa_mut_counts[name] = count_aa_mutations(aa_seqs[name], wt_aa)

        strata = [[] for _ in range(n_strata)]
        for name in passed:
            mc = aa_mut_counts[name]
            for si in range(n_strata):
                if bins[si] <= mc < bins[si + 1]:
                    strata[si].append(name)
                    break

        selected = []
        for si in range(n_strata):
            lo, hi = bins[si], bins[si + 1]
            hi_label = f"{hi:.0f}" if hi != float("inf") else "+"
            n_slots = slots_per + (1 if si < remainder else 0)
            stratum_sel = greedy_maxmin_select(
                strata[si], aa_seqs, all_scores, n_slots, score_floor,
            )
            print(f"  Stratum {lo:.0f}-{hi_label} aa mutations: "
                  f"{len(stratum_sel)}/{n_slots} selected from {len(strata[si])} eligible")
            selected.extend(stratum_sel)

        print(f"\nSelected {len(selected)}/{panel_size} candidates (stratified)")
    else:
        selected = greedy_maxmin_select(
            passed, aa_seqs, all_scores, panel_size, score_floor,
        )
        print(f"\nSelected {len(selected)}/{panel_size} candidates")

    # ── Write outputs ──────────────────────────────────────────────────────

    # Panel FASTA (NT)
    with open(os.path.join(outdir, "panel.fasta"), "w") as fh:
        for name in selected:
            seq = nuc_by_name[name]
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i : i + 80] + "\n")

    # Panel FASTA (AA)
    with open(os.path.join(outdir, "panel_aa.fasta"), "w") as fh:
        for name in selected:
            fh.write(f">{name}\n{aa_seqs[name]}\n")

    # WT comparison
    wt_rows = []
    for name in passed:
        aa = aa_seqs[name]
        nuc = nuc_by_name[name]
        wt_rows.append({
            "name": name,
            "in_panel": name in selected,
            "aa_length": len(aa),
            "aa_identity_to_wt": f"{aa_identity(aa, wt_aa):.6f}" if wt_aa else "",
            "aa_mutations_vs_wt": count_aa_mutations(aa, wt_aa) if wt_aa else "",
            "nt_identity_to_wt": f"{nt_identity(nuc, wt_nuc):.6f}" if wt_nuc else "",
            "gc_fraction": f"{gc_fraction(nuc):.4f}",
            "score": f"{all_scores.get(name, 0):.6f}",
        })
    wt_path = os.path.join(outdir, "wt_comparison.tsv")
    with open(wt_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(wt_rows[0].keys()) if wt_rows else [],
                                delimiter="\t")
        writer.writeheader()
        writer.writerows(wt_rows)

    # Panel stats
    panel_rows = []
    for rank, name in enumerate(selected, 1):
        aa = aa_seqs[name]
        min_dist_to_others = float("inf")
        for other in selected:
            if other != name:
                d = aa_distance(aa, aa_seqs[other])
                if d < min_dist_to_others:
                    min_dist_to_others = d

        panel_rows.append({
            "rank": rank,
            "name": name,
            "aa_length": len(aa),
            "aa_identity_to_wt": f"{aa_identity(aa, wt_aa):.6f}" if wt_aa else "",
            "aa_mutations_vs_wt": count_aa_mutations(aa, wt_aa) if wt_aa else "",
            "score": f"{all_scores.get(name, 0):.6f}",
            "min_aa_dist_to_panel": f"{min_dist_to_others:.6f}" if min_dist_to_others < float("inf") else "",
        })

    tsv_path = os.path.join(outdir, "panel_stats.tsv")
    if panel_rows:
        with open(tsv_path, "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(panel_rows[0].keys()),
                                    delimiter="\t")
            writer.writeheader()
            writer.writerows(panel_rows)

    # Pairwise distance matrix
    if len(selected) > 1:
        dist_path = os.path.join(outdir, "pairwise_distances.tsv")
        with open(dist_path, "w") as fh:
            fh.write("name_a\tname_b\taa_distance\taa_identity\tnt_identity\n")
            for i, a in enumerate(selected):
                for b in selected[i + 1 :]:
                    aa_dist = aa_distance(aa_seqs[a], aa_seqs[b])
                    aa_id = aa_identity(aa_seqs[a], aa_seqs[b])
                    nt_id = nt_identity(nuc_by_name[a], nuc_by_name[b])
                    fh.write(f"{a}\t{b}\t{aa_dist:.6f}\t{aa_id:.6f}\t{nt_id:.6f}\n")

    # Summary
    summary = {
        "total_candidates": len(nuc_records),
        "passed_prefilter": len(passed),
        "failed_prefilter": len(failed),
        "panel_size": len(selected),
        "target_size": panel_size,
        "score_floor": score_floor if score_floor > float("-inf") else None,
        "wt_name": wt_name,
    }

    if len(selected) > 1:
        all_dists = []
        all_wt_aa_ids = []
        for i, a in enumerate(selected):
            if wt_aa:
                all_wt_aa_ids.append(aa_identity(aa_seqs[a], wt_aa))
            for b in selected[i + 1 :]:
                all_dists.append(aa_distance(aa_seqs[a], aa_seqs[b]))

        summary.update({
            "mean_pairwise_aa_distance": statistics.mean(all_dists),
            "min_pairwise_aa_distance": min(all_dists),
            "max_pairwise_aa_distance": max(all_dists),
            "median_pairwise_aa_distance": statistics.median(all_dists),
        })
        if all_wt_aa_ids:
            summary.update({
                "mean_aa_identity_to_wt": statistics.mean(all_wt_aa_ids),
                "min_aa_identity_to_wt": min(all_wt_aa_ids),
                "max_aa_identity_to_wt": max(all_wt_aa_ids),
            })

    summary_path = os.path.join(outdir, "selection_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    # Print report
    print()
    if "mean_pairwise_aa_distance" in summary:
        print(f"  Pairwise AA distance:  mean={summary['mean_pairwise_aa_distance']:.4f}  "
              f"min={summary['min_pairwise_aa_distance']:.4f}  "
              f"max={summary['max_pairwise_aa_distance']:.4f}")
    if "mean_aa_identity_to_wt" in summary:
        print(f"  AA identity to WT:     mean={summary['mean_aa_identity_to_wt']:.4f}  "
              f"min={summary['min_aa_identity_to_wt']:.4f}  "
              f"max={summary['max_aa_identity_to_wt']:.4f}")
    print(f"  Outputs in: {outdir}")

    return selected, summary


def main():
    parser = argparse.ArgumentParser(
        description="Diversity selection for wet-lab synthesis panel",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--candidates", required=True,
                        help="FASTA of candidates that passed the filter cascade")
    parser.add_argument("--scores", default=None,
                        help="Composite or log-likelihood scores TSV")
    parser.add_argument("--score-col", default="composite_score",
                        help="Column name in scores TSV to use for viability ranking")
    parser.add_argument("--wt-fasta", default=None,
                        help="FASTA containing the wild-type sequence")
    parser.add_argument("--wt-name", default="WT_gp22",
                        help="Header name of the WT sequence in --wt-fasta")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/selection")
    parser.add_argument("--panel-size", type=int, default=None,
                        help="Override panel size from config")
    parser.add_argument("--stratify", type=int, nargs="+", default=None,
                        help="AA mutation count boundaries for stratified selection. "
                             "E.g. --stratify 10 30 splits into <10, 10-30, >30 aa changes "
                             "and allocates equal panel slots per stratum.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    if args.panel_size is not None:
        cfg.setdefault("selection", {})["panel_size"] = args.panel_size

    selected, summary = run_selection(
        args.candidates, args.scores, args.wt_fasta, args.wt_name,
        cfg, args.outdir, args.score_col, strata_boundaries=args.stratify,
    )

    print(f"\nSelected {summary['panel_size']}/{summary['target_size']} candidates")
    return 0


if __name__ == "__main__":
    sys.exit(main())
