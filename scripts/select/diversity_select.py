#!/usr/bin/env python3
"""Stage 5 — greedy max-min diversity selection.

Selects a panel of candidates that maximizes minimum pairwise amino-acid
distance while respecting a viability score floor. This is a joint objective,
not a post-filter: pure distance optimization picks the least viable sequences.

Algorithm:
  1. Start with the candidate whose best viability score is highest (seed).
  2. Greedily add the candidate that maximizes the minimum AA distance to
     any already-selected candidate, subject to score >= floor.
  3. Stop when panel_size is reached or no candidates above the floor remain.

Usage:
    python -I scripts/select/diversity_select.py \
        --candidates results/filter/tier2_annotation/tier2_pass.fasta \
        --scores results/score/loglikelihood/loglikelihood_scores.tsv \
        --structure-scores results/score/structure/structure_scores.tsv \
        --config config/project.yaml \
        --outdir results/selection
"""

import argparse
import csv
import json
import os
import sys
from pathlib import Path

import yaml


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
    codon_table = {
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
    prot = []
    seq = nuc_seq.upper()
    for i in range(frame, len(seq) - 2, 3):
        codon = seq[i : i + 3]
        aa = codon_table.get(codon, "X")
        if aa == "*":
            break
        prot.append(aa)
    return "".join(prot)


def aa_identity(seq_a, seq_b):
    """Fraction of identical positions (global, no gaps)."""
    if not seq_a or not seq_b:
        return 0.0
    min_len = min(len(seq_a), len(seq_b))
    max_len = max(len(seq_a), len(seq_b))
    matches = sum(1 for i in range(min_len) if seq_a[i] == seq_b[i])
    return matches / max_len


def aa_distance(seq_a, seq_b):
    """1 - identity."""
    return 1.0 - aa_identity(seq_a, seq_b)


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


def greedy_maxmin_select(candidates, aa_seqs, viability_scores,
                         panel_size, score_floor):
    """Greedy max-min selection.

    candidates: list of names
    aa_seqs: {name: aa_string}
    viability_scores: {name: float}
    panel_size: target panel size
    score_floor: minimum viability to consider

    Returns list of selected names in selection order.
    """
    eligible = [
        c for c in candidates
        if c in aa_seqs and viability_scores.get(c, float("-inf")) >= score_floor
    ]

    if not eligible:
        return []

    # Seed: highest viability
    seed = max(eligible, key=lambda c: viability_scores.get(c, 0))
    selected = [seed]
    remaining = set(eligible) - {seed}

    # Precompute distances lazily via cache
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


def run_selection(candidates_path, scores_path, structure_path, config, outdir):
    """Run diversity selection and write results."""
    os.makedirs(outdir, exist_ok=True)

    sel_cfg = config["selection"]
    panel_size = sel_cfg.get("panel_size", 24)
    score_floor = sel_cfg.get("viability_score_floor")
    if score_floor is None:
        score_floor = float("-inf")

    # Load candidates
    nuc_records = list(parse_fasta(candidates_path))
    aa_seqs = {name: translate(seq) for name, seq in nuc_records}
    nuc_by_name = {name: seq for name, seq in nuc_records}
    candidate_names = [name for name, _ in nuc_records]

    # Load scores
    ll_scores = load_scores(scores_path, "mean_loglik") if scores_path else {}
    struct_scores = load_scores(structure_path, "mean_plddt") if structure_path else {}

    # Composite viability: use loglikelihood as primary, pLDDT as tiebreaker
    viability = {}
    for name in candidate_names:
        ll = ll_scores.get(name, 0)
        plddt = struct_scores.get(name, 0)
        viability[name] = ll + 0.01 * plddt

    # Select
    selected = greedy_maxmin_select(
        candidate_names, aa_seqs, viability, panel_size, score_floor,
    )

    # Write selected panel
    panel_fasta = os.path.join(outdir, "panel.fasta")
    with open(panel_fasta, "w") as fh:
        for name in selected:
            seq = nuc_by_name[name]
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i : i + 80] + "\n")

    panel_aa_fasta = os.path.join(outdir, "panel_aa.fasta")
    with open(panel_aa_fasta, "w") as fh:
        for name in selected:
            fh.write(f">{name}\n{aa_seqs[name]}\n")

    # Panel statistics
    rows = []
    for rank, name in enumerate(selected, 1):
        min_dist_to_others = float("inf")
        for other in selected:
            if other != name:
                d = aa_distance(aa_seqs[name], aa_seqs[other])
                if d < min_dist_to_others:
                    min_dist_to_others = d

        rows.append({
            "rank": rank,
            "name": name,
            "aa_length": len(aa_seqs[name]),
            "loglikelihood": f"{ll_scores.get(name, 0):.4f}",
            "mean_plddt": f"{struct_scores.get(name, 0):.2f}",
            "viability": f"{viability[name]:.4f}",
            "min_aa_dist_to_panel": f"{min_dist_to_others:.4f}" if min_dist_to_others < float("inf") else "",
        })

    tsv_path = os.path.join(outdir, "panel_stats.tsv")
    fieldnames = ["rank", "name", "aa_length", "loglikelihood", "mean_plddt",
                  "viability", "min_aa_dist_to_panel"]
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    # Summary
    if len(selected) > 1:
        all_dists = []
        for i, a in enumerate(selected):
            for b in selected[i + 1 :]:
                all_dists.append(aa_distance(aa_seqs[a], aa_seqs[b]))
        import statistics
        summary = {
            "panel_size": len(selected),
            "target_size": panel_size,
            "mean_pairwise_aa_distance": statistics.mean(all_dists),
            "min_pairwise_aa_distance": min(all_dists),
            "max_pairwise_aa_distance": max(all_dists),
            "score_floor": score_floor,
        }
    else:
        summary = {"panel_size": len(selected), "target_size": panel_size}

    summary_path = os.path.join(outdir, "selection_summary.json")
    with open(summary_path, "w") as fh:
        json.dump(summary, fh, indent=2, default=str)

    return selected, summary


def main():
    parser = argparse.ArgumentParser(description="Greedy max-min diversity selection")
    parser.add_argument("--candidates", required=True, help="FASTA of filtered candidates")
    parser.add_argument("--scores", default=None, help="Log-likelihood scores TSV")
    parser.add_argument("--structure-scores", default=None, help="Structure scores TSV")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/selection")
    args = parser.parse_args()

    cfg = load_config(args.config)
    selected, summary = run_selection(
        args.candidates, args.scores, args.structure_scores, cfg, args.outdir,
    )

    print(f"\nSelected {summary['panel_size']}/{summary['target_size']} candidates")
    if "mean_pairwise_aa_distance" in summary:
        print(f"  mean pairwise AA distance: {summary['mean_pairwise_aa_distance']:.4f}")
        print(f"  min pairwise AA distance:  {summary['min_pairwise_aa_distance']:.4f}")


if __name__ == "__main__":
    main()
