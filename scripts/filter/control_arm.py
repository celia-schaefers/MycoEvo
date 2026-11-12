#!/usr/bin/env python3
"""Control arm — the validation that makes the filter cascade trustworthy.

Before trusting any ranking, scores four sets through the identical cascade
and checks that the stack separates known functional mutations from random ones:

  1. WT gp22          — must pass everything (sanity check)
  2. Known mutants     — must score well (functional reference)
  3. Random mutants    — must score poorly (negative control)
  4. Candidates        — the actual output (test set)

If known mutants and random mutants are not separable, the cascade is not ready
to pick candidates. This script quantifies separation with AUROC and reports
it as the go/no-go gate.

Usage:
    python -I scripts/filter/control_arm.py \
        --wt data/interim/reference/gp22_nuc.fasta \
        --known-mutants data/interim/controls/known_mutants.fasta \
        --random-mutants data/interim/controls/random_mutants.fasta \
        --candidates results/filter/tier2_annotation/tier2_pass.fasta \
        --scores-dir results/score \
        --config config/project.yaml \
        --outdir results/validation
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
    """Yield (header, sequence) tuples."""
    if not path or not os.path.exists(path):
        return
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


def load_scores(tsv_path, score_col):
    """Load a TSV of scores into {name: float} dict."""
    scores = {}
    if not os.path.exists(tsv_path):
        return scores
    with open(tsv_path) as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            name = row["name"]
            try:
                scores[name] = float(row[score_col])
            except (ValueError, KeyError):
                continue
    return scores


def auroc(positives, negatives):
    """Compute AUROC from two lists of scores. Positives should score higher."""
    if not positives or not negatives:
        return float("nan")

    n_pos = len(positives)
    n_neg = len(negatives)
    concordant = 0
    tied = 0

    for p in positives:
        for n in negatives:
            if p > n:
                concordant += 1
            elif p == n:
                tied += 1

    return (concordant + 0.5 * tied) / (n_pos * n_neg)


def edit_distance(seq_a, seq_b):
    """Levenshtein distance between two sequences."""
    if len(seq_a) < len(seq_b):
        return edit_distance(seq_b, seq_a)
    if not seq_b:
        return len(seq_a)

    prev = list(range(len(seq_b) + 1))
    for i, ca in enumerate(seq_a):
        curr = [i + 1]
        for j, cb in enumerate(seq_b):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j] + 1, prev[j + 1] + 1, prev[j] + cost))
        prev = curr
    return prev[-1]


def generate_random_mutants(wt_seq, known_mutant_seqs, n_mutants, seed=42):
    """Generate random mutants at matched edit distances to known mutants.

    For each known mutant, computes its edit distance to WT, then generates
    a random sequence at that same distance by random substitution.
    """
    import random

    rng = random.Random(seed)
    bases = list("ACGT")

    distances = []
    for ms in known_mutant_seqs:
        d = edit_distance(wt_seq, ms)
        distances.append(d)

    if not distances:
        distances = [10]

    mutants = []
    for i in range(n_mutants):
        d = distances[i % len(distances)]
        seq = list(wt_seq)
        positions = rng.sample(range(len(seq)), min(d, len(seq)))
        for pos in positions:
            orig = seq[pos]
            choices = [b for b in bases if b != orig]
            seq[pos] = rng.choice(choices)
        mutants.append((f"random_mut_{i:04d}", "".join(seq)))

    return mutants


def run_control_arm(wt_path, known_path, random_path, candidates_path,
                    scores_dir, config, outdir):
    """Run the full control arm analysis."""
    os.makedirs(outdir, exist_ok=True)

    # Load sequences
    wt_seqs = list(parse_fasta(wt_path))
    known_seqs = list(parse_fasta(known_path)) if known_path else []
    random_seqs = list(parse_fasta(random_path)) if random_path else []
    candidate_seqs = list(parse_fasta(candidates_path)) if candidates_path else []

    wt_names = {n for n, _ in wt_seqs}
    known_names = {n for n, _ in known_seqs}
    random_names = {n for n, _ in random_seqs}

    # If no random mutants provided but we have WT and known mutants, generate them
    if not random_seqs and wt_seqs and known_seqs:
        print("Generating matched random mutants...", flush=True)
        wt_name, wt_seq = wt_seqs[0]
        known_only_seqs = [s for _, s in known_seqs]
        random_seqs = generate_random_mutants(
            wt_seq, known_only_seqs, n_mutants=len(known_seqs) * 3,
        )
        random_names = {n for n, _ in random_seqs}

        # Write generated random mutants for reproducibility
        rand_out = os.path.join(outdir, "generated_random_mutants.fasta")
        with open(rand_out, "w") as fh:
            for name, seq in random_seqs:
                fh.write(f">{name}\n{seq}\n")

    # Load scoring results
    ll_scores = load_scores(
        os.path.join(scores_dir, "loglikelihood", "loglikelihood_scores.tsv"),
        "mean_loglik",
    )
    struct_scores = load_scores(
        os.path.join(scores_dir, "structure", "structure_scores.tsv"),
        "mean_plddt",
    )

    # Classify scores by set
    def get_set_scores(names, score_dict):
        return [score_dict[n] for n in names if n in score_dict]

    results = {}

    for score_name, score_dict in [("loglikelihood", ll_scores), ("plddt", struct_scores)]:
        wt_scores = get_set_scores(wt_names, score_dict)
        known_scores = get_set_scores(known_names, score_dict)
        random_scores_list = get_set_scores(random_names, score_dict)

        auc = auroc(known_scores, random_scores_list)

        results[score_name] = {
            "wt_mean": sum(wt_scores) / len(wt_scores) if wt_scores else None,
            "known_mean": sum(known_scores) / len(known_scores) if known_scores else None,
            "random_mean": sum(random_scores_list) / len(random_scores_list) if random_scores_list else None,
            "auroc_known_vs_random": auc,
            "n_wt": len(wt_scores),
            "n_known": len(known_scores),
            "n_random": len(random_scores_list),
            "separation_adequate": auc > 0.7 if not (auc != auc) else None,
        }

    # Tier-1 pass rates per set
    from tier1_sequence import run_tier1, load_config as _lc

    tier1_results = {}
    for set_name, seqs in [("wt", wt_seqs), ("known", known_seqs),
                           ("random", random_seqs)]:
        if not seqs:
            continue
        set_fasta = os.path.join(outdir, f"{set_name}_input.fasta")
        with open(set_fasta, "w") as fh:
            for name, seq in seqs:
                fh.write(f">{name}\n{seq}\n")

        set_outdir = os.path.join(outdir, f"tier1_{set_name}")
        wt_len = len(wt_seqs[0][1]) if wt_seqs else None
        _, _, stats = run_tier1(set_fasta, config, set_outdir, wt_len)
        tier1_results[set_name] = stats

    # Overall verdict
    all_adequate = all(
        r.get("separation_adequate") is True
        for r in results.values()
        if r.get("separation_adequate") is not None
    )
    wt_passes_tier1 = tier1_results.get("wt", {}).get("pass", 0) > 0

    verdict = {
        "cascade_ready": all_adequate and wt_passes_tier1,
        "wt_passes_tier1": wt_passes_tier1,
        "score_separation": results,
        "tier1_pass_rates": tier1_results,
    }

    # Write report
    report_path = os.path.join(outdir, "control_arm_report.json")
    with open(report_path, "w") as fh:
        json.dump(verdict, fh, indent=2, default=str)

    # Human-readable summary
    summary_path = os.path.join(outdir, "control_arm_summary.txt")
    with open(summary_path, "w") as fh:
        fh.write("CONTROL ARM SUMMARY\n")
        fh.write("=" * 60 + "\n\n")

        fh.write(f"Cascade ready: {'YES' if verdict['cascade_ready'] else 'NO'}\n")
        fh.write(f"WT passes tier 1: {'YES' if wt_passes_tier1 else 'NO'}\n\n")

        for score_name, r in results.items():
            fh.write(f"--- {score_name} ---\n")
            fh.write(f"  WT mean:     {r['wt_mean']}\n")
            fh.write(f"  Known mean:  {r['known_mean']}\n")
            fh.write(f"  Random mean: {r['random_mean']}\n")
            fh.write(f"  AUROC (known vs random): {r['auroc_known_vs_random']:.4f}\n")
            fh.write(f"  Separation adequate: {r['separation_adequate']}\n\n")

        fh.write("--- Tier-1 pass rates ---\n")
        for set_name, stats in tier1_results.items():
            fh.write(f"  {set_name}: {stats['pass']}/{stats['total']} "
                     f"({stats['pass_rate']:.1%})\n")

    return verdict


def main():
    parser = argparse.ArgumentParser(description="Control arm validation")
    parser.add_argument("--wt", required=True, help="WT gp22 FASTA")
    parser.add_argument("--known-mutants", default=None, help="Known functional mutants FASTA")
    parser.add_argument("--random-mutants", default=None, help="Random mutants FASTA")
    parser.add_argument("--candidates", default=None, help="Candidate FASTA")
    parser.add_argument("--scores-dir", default="results/score",
                        help="Dir with loglikelihood/ and structure/ subdirs")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/validation")
    args = parser.parse_args()

    cfg = load_config(args.config)
    verdict = run_control_arm(
        args.wt, args.known_mutants, args.random_mutants, args.candidates,
        args.scores_dir, cfg, args.outdir,
    )

    ready = verdict["cascade_ready"]
    print(f"\nCascade ready: {'YES' if ready else 'NO'}")
    if not ready:
        print("  The filter cascade cannot yet separate known functional mutants")
        print("  from random mutants. Do not trust candidate rankings.")


if __name__ == "__main__":
    main()
