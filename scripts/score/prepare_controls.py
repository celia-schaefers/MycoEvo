#!/usr/bin/env python3
"""Build the control-arm FASTA for calibrating the scoring pipeline.

The control arm is the ground truth that every threshold is set from.
Without it, filter cutoffs are arbitrary. With it, the thesis can say
"the tier-3 log-likelihood threshold was chosen to pass 95% of known
functional mutants while rejecting 90% of random controls."

Three sequence classes:
  1. **wild_type** — the unmodified BPs gp22 CDS. Must pass everything.
  2. **known_mutants** — literature-documented gp22 variants with known
     phenotypes (functional or nonfunctional). Defined in
     data/reference/known_mutants.yaml, either as point mutations applied
     to WT or as full sequences.
  3. **random_controls** — synthetic sequences matched to the known mutants
     in length and GC content, but with random substitutions at the same
     edit distance. Must score poorly, or the pipeline has no power.

The `matched_edit_distance` flag (config/project.yaml `controls`) means
each random control has the same Hamming distance to WT as the functional
mutant it is matched to, so any scoring difference comes from *where* the
mutations are, not *how many* there are.

Outputs (all in --outdir):
  controls.fasta         combined multi-FASTA with class labels in headers
  controls.tsv           metadata table (name, class, n_mutations, gc, ...)
  controls_aa.fasta      translated protein sequences

Usage (from repo root, inside mycoevo-bio env):
    python -I scripts/score/prepare_controls.py
    python -I scripts/score/prepare_controls.py \
        --wt data/reference/BPs_gp22.fna \
        --mutants data/reference/known_mutants.yaml \
        --n-random 50
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = REPO_ROOT / "config" / "project.yaml"
DEFAULT_WT = REPO_ROOT / "data" / "reference" / "BPs_gp22.fna"
DEFAULT_MUTANTS = REPO_ROOT / "data" / "reference" / "known_mutants.yaml"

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


def parse_fasta(path):
    """Yield (header, sequence) tuples."""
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


def translate(nuc_seq):
    """Translate nucleotide to amino acid (standard code, frame 0)."""
    prot = []
    for i in range(0, len(nuc_seq) - 2, 3):
        codon = nuc_seq[i:i + 3]
        aa = CODON_TABLE.get(codon, "X")
        if aa == "*":
            break
        prot.append(aa)
    return "".join(prot)


def gc_fraction(seq):
    gc = seq.count("G") + seq.count("C")
    return gc / len(seq) if seq else 0.0


def hamming(a, b):
    return sum(c1 != c2 for c1, c2 in zip(a, b))


REVERSE_CODON_TABLE = {}
for _codon, _aa in CODON_TABLE.items():
    REVERSE_CODON_TABLE.setdefault(_aa, []).append(_codon)


def apply_mutations(wt_seq, mutations):
    """Apply a list of {pos, ref, alt} point mutations to a sequence.

    Positions are 1-indexed nucleotide positions relative to CDS start.
    Validates that the ref base matches before substituting.
    """
    seq = list(wt_seq)
    for mut in mutations:
        pos = mut["pos"] - 1
        ref = mut["ref"].upper()
        alt = mut["alt"].upper()
        if pos < 0 or pos >= len(seq):
            raise ValueError(f"position {mut['pos']} out of range (len={len(seq)})")
        if seq[pos] != ref:
            raise ValueError(
                f"position {mut['pos']}: expected {ref}, found {seq[pos]} — "
                f"check coordinates against the WT CDS"
            )
        seq[pos] = alt
    return "".join(seq)


def apply_aa_mutations(wt_seq, aa_mutations):
    """Apply amino acid mutations by finding the minimum nucleotide change.

    Each mutation is {pos, ref, alt} at the amino acid level (1-indexed).
    Looks up the WT codon at that position, verifies it encodes `ref`,
    then picks the codon for `alt` that differs by the fewest nucleotides
    (preferring transitions over transversions as a tiebreaker).
    """
    seq = list(wt_seq)
    for mut in aa_mutations:
        aa_pos = mut["pos"]
        ref_aa = mut["ref"].upper()
        alt_aa = mut["alt"].upper()

        codon_start = (aa_pos - 1) * 3
        if codon_start + 3 > len(seq):
            raise ValueError(f"aa position {aa_pos} out of range (CDS has {len(seq)//3} codons)")

        wt_codon = "".join(seq[codon_start:codon_start + 3])
        wt_aa = CODON_TABLE.get(wt_codon, "X")
        if wt_aa != ref_aa:
            raise ValueError(
                f"aa position {aa_pos}: WT codon {wt_codon} encodes {wt_aa}, "
                f"not {ref_aa} — check coordinates"
            )

        target_codons = REVERSE_CODON_TABLE.get(alt_aa, [])
        if not target_codons:
            raise ValueError(f"no codon encodes {alt_aa}")

        def codon_distance(candidate):
            diffs = sum(a != b for a, b in zip(wt_codon, candidate))
            transitions = sum(
                (a in "AG" and b in "AG") or (a in "CT" and b in "CT")
                for a, b in zip(wt_codon, candidate) if a != b
            )
            return (diffs, -transitions)

        best = min(target_codons, key=codon_distance)
        for i, (old, new) in enumerate(zip(wt_codon, best)):
            seq[codon_start + i] = new

        n_changes = sum(a != b for a, b in zip(wt_codon, best))
        print(f"  {ref_aa}{aa_pos}{alt_aa}: codon {wt_codon}→{best} "
              f"({n_changes} nt change{'s' if n_changes > 1 else ''})")

    return "".join(seq)


def generate_random_control(wt_seq, n_mutations, rng, max_attempts=1000):
    """Generate a random mutant matched in length + edit distance to WT.

    Substitutes n_mutations random positions with a different base,
    preserving length. GC content is not forced to match — random
    substitution in a 66.6% GC sequence stays near that GC naturally,
    and any deviation is itself informative (the scoring should catch it).
    """
    bases = "ACGT"
    seq = list(wt_seq)
    positions = rng.sample(range(len(seq)), n_mutations)
    for pos in positions:
        original = seq[pos]
        alternatives = [b for b in bases if b != original]
        seq[pos] = rng.choice(alternatives)
    return "".join(seq)


def generate_truncations(wt_seq):
    """Premature stop codons at 25%, 50%, 75% of the CDS.

    Definitively nonfunctional — must fail tier 1 (frame) and tier 4
    (pLDDT collapse on the truncated portion). Any pipeline that passes
    these is broken.
    """
    results = []
    n_codons = len(wt_seq) // 3
    for frac in (0.25, 0.50, 0.75):
        pos = int(n_codons * frac)
        codon_start = pos * 3
        seq = list(wt_seq)
        seq[codon_start:codon_start + 3] = list("TAA")
        name = f"truncation_{int(frac*100)}pct"
        results.append((name, "".join(seq), {
            "class": "synthetic_negative",
            "phenotype": "nonfunctional",
            "n_mutations": 3,
            "source": "synthetic (premature stop)",
            "host_change": "",
        }))
    return results


def generate_synonymous(wt_seq, positions, rng):
    """Synonymous codon swaps at the same positions as functional mutations.

    Same protein, different DNA. Tests whether the DNA-level scorer
    (tier 3 log-likelihood) can distinguish codon choice from amino acid
    identity. Should pass structure filters but may differ in log-likelihood.
    """
    results = []
    wt_prot = translate(wt_seq)

    for aa_pos in positions:
        codon_start = (aa_pos - 1) * 3
        if codon_start + 3 > len(wt_seq):
            continue
        wt_codon = wt_seq[codon_start:codon_start + 3]
        wt_aa = CODON_TABLE.get(wt_codon, "X")
        synonyms = [c for c in REVERSE_CODON_TABLE.get(wt_aa, []) if c != wt_codon]
        if not synonyms:
            continue
        alt_codon = rng.choice(synonyms)
        seq = list(wt_seq)
        seq[codon_start:codon_start + 3] = list(alt_codon)
        n_nt = sum(a != b for a, b in zip(wt_codon, alt_codon))
        name = f"synonymous_{wt_aa}{aa_pos}"
        results.append((name, "".join(seq), {
            "class": "synonymous_control",
            "phenotype": "expected_functional",
            "n_mutations": n_nt,
            "source": f"synthetic (codon swap at {wt_aa}{aa_pos})",
            "host_change": "",
        }))
    return results


# Conservative amino acid substitutions for the functional mutation sites.
# Chosen to have similar physicochemical properties to the *functional* alt
# residue so any score difference comes from the specific identity, not
# gross chemistry.
CONSERVATIVE_ALTS = {
    ("A", "V", 306): [("G", "nonpolar, smaller"), ("I", "nonpolar, branched like V")],
    ("L", "R", 462): [("K", "positive charge like R"), ("H", "positive, aromatic")],
    ("A", "E", 604): [("D", "negative charge like E"), ("Q", "polar amide, similar size")],
    ("G", "R", 780): [("K", "positive charge like R"), ("Q", "polar, uncharged")],
}


def generate_conservative(wt_seq, rng):
    """Conservative substitutions at functional mutation sites.

    Same positions as the known functional mutants, but different amino
    acid identity. These are the most informative controls: they let the
    thesis say "A306V scores X while A306G scores Y at the same position,
    isolating substitution identity from position."
    """
    results = []
    for (wt_aa, func_aa, aa_pos), alts in CONSERVATIVE_ALTS.items():
        for alt_aa, reason in alts:
            try:
                seq = apply_aa_mutations(wt_seq, [{"pos": aa_pos, "ref": wt_aa, "alt": alt_aa}])
            except ValueError as e:
                print(f"  SKIP conservative {wt_aa}{aa_pos}{alt_aa}: {e}")
                continue
            n_nt = hamming(wt_seq, seq)
            name = f"conservative_{wt_aa}{aa_pos}{alt_aa}"
            results.append((name, seq, {
                "class": "conservative_control",
                "phenotype": "unknown",
                "n_mutations": n_nt,
                "source": f"synthetic ({reason})",
                "host_change": "",
            }))
    return results


def load_wt(path):
    """Load the WT gp22 CDS from a FASTA file."""
    records = list(parse_fasta(path))
    if not records:
        raise FileNotFoundError(f"no records in {path}")
    name, seq = records[0]
    if not all(c in "ACGT" for c in seq):
        raise ValueError(f"WT sequence contains non-ACGT characters")
    return name, seq


def load_known_mutants(path, wt_seq):
    """Load known mutants from YAML. Returns list of (id, seq, metadata)."""
    with open(path) as fh:
        data = yaml.safe_load(fh)

    entries = data.get("mutants", [])
    if not entries:
        return []

    results = []
    for entry in entries:
        mid = entry["id"]
        phenotype = entry.get("phenotype", "unknown")
        source = entry.get("source", "")

        if entry.get("fasta_path"):
            fasta_path = Path(entry["fasta_path"])
            if not fasta_path.is_absolute():
                fasta_path = REPO_ROOT / fasta_path
            recs = list(parse_fasta(fasta_path))
            if not recs:
                print(f"WARNING: no records in {fasta_path} for {mid}", file=sys.stderr)
                continue
            _, seq = recs[0]
            n_mut = hamming(wt_seq, seq)
        elif entry.get("mutations"):
            seq = apply_mutations(wt_seq, entry["mutations"])
            n_mut = len(entry["mutations"])
        elif "aa_mutations" in entry:
            aa_muts = entry["aa_mutations"]
            if aa_muts:
                seq = apply_aa_mutations(wt_seq, aa_muts)
            else:
                seq = wt_seq
            n_mut = hamming(wt_seq, seq)
        else:
            print(f"WARNING: {mid} has neither mutations, aa_mutations, "
                  f"nor fasta_path, skipping", file=sys.stderr)
            continue

        results.append((mid, seq, {
            "class": "known_mutant",
            "phenotype": phenotype,
            "source": source,
            "n_mutations": n_mut,
            "host_change": entry.get("host_change", ""),
        }))

    return results


def write_fasta(path, records):
    """Write [(name, seq), ...] to a FASTA file."""
    with open(path, "w") as fh:
        for name, seq in records:
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i:i + 80] + "\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--wt", type=Path, default=DEFAULT_WT,
                        help="WT gp22 nucleotide FASTA")
    parser.add_argument("--mutants", type=Path, default=DEFAULT_MUTANTS,
                        help="known mutants YAML")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--outdir", type=Path, default=REPO_ROOT / "data" / "reference" / "controls")
    parser.add_argument("--n-random", type=int, default=50,
                        help="random controls per edit-distance class (default: 50)")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # 1. Wild type
    wt_name, wt_seq = load_wt(args.wt)
    print(f"WT: {wt_name}, {len(wt_seq)} bp, GC={gc_fraction(wt_seq):.3f}")

    all_records = []  # (name, nuc_seq)
    metadata = []     # dicts for the TSV

    wt_id = "WT_gp22"
    all_records.append((wt_id, wt_seq))
    metadata.append({
        "name": wt_id,
        "class": "wild_type",
        "phenotype": "functional",
        "n_mutations": 0,
        "length_bp": len(wt_seq),
        "gc": f"{gc_fraction(wt_seq):.4f}",
        "source": "BPs reference",
        "host_change": "",
        "notes": "",
    })

    # 2. Known mutants
    known = []
    if args.mutants.exists():
        known = load_known_mutants(args.mutants, wt_seq)
        for mid, seq, meta in known:
            all_records.append((mid, seq))
            metadata.append({
                "name": mid,
                "class": meta["class"],
                "phenotype": meta["phenotype"],
                "n_mutations": meta["n_mutations"],
                "length_bp": len(seq),
                "gc": f"{gc_fraction(seq):.4f}",
                "source": meta["source"],
                "host_change": meta.get("host_change", ""),
                "notes": "",
            })
        print(f"Known mutants: {len(known)}")
    else:
        print(f"No known mutants file at {args.mutants} — generating controls "
              f"at default edit distances")

    # 3. Random controls
    rng = random.Random(args.seed)

    if known:
        edit_distances = sorted(set(meta["n_mutations"] for _, _, meta in known))
    else:
        # Default edit distances when no known mutants are defined yet:
        # 1, 3, 5, 10, 20 substitutions — spanning single-SNP to moderate divergence.
        edit_distances = [1, 3, 5, 10, 20]

    n_random_total = 0
    for d in edit_distances:
        if d == 0:
            continue
        for i in range(args.n_random):
            name = f"random_d{d}_{i:03d}"
            seq = generate_random_control(wt_seq, d, rng)
            all_records.append((name, seq))
            metadata.append({
                "name": name,
                "class": "random_control",
                "phenotype": "expected_nonfunctional",
                "n_mutations": d,
                "length_bp": len(seq),
                "gc": f"{gc_fraction(seq):.4f}",
                "source": "synthetic",
                "host_change": "",
                "notes": f"matched edit distance d={d}",
            })
            n_random_total += 1

    print(f"Random controls: {n_random_total} across {len(edit_distances)} "
          f"edit distances {edit_distances}")

    # 4. Synthetic negative controls — truncations
    truncations = generate_truncations(wt_seq)
    for name, seq, meta in truncations:
        all_records.append((name, seq))
        metadata.append({
            "name": name, "class": meta["class"], "phenotype": meta["phenotype"],
            "n_mutations": meta["n_mutations"], "length_bp": len(seq),
            "gc": f"{gc_fraction(seq):.4f}", "source": meta["source"],
            "host_change": "", "notes": "must fail — premature stop",
        })
    print(f"Truncation controls: {len(truncations)}")

    # 5. Synonymous controls at functional mutation sites
    functional_positions = [306, 462, 604, 780]
    synonymous = generate_synonymous(wt_seq, functional_positions, rng)
    for name, seq, meta in synonymous:
        all_records.append((name, seq))
        metadata.append({
            "name": name, "class": meta["class"], "phenotype": meta["phenotype"],
            "n_mutations": meta["n_mutations"], "length_bp": len(seq),
            "gc": f"{gc_fraction(seq):.4f}", "source": meta["source"],
            "host_change": "", "notes": "same protein, different codon",
        })
    print(f"Synonymous controls: {len(synonymous)}")

    # 6. Conservative substitutions at functional mutation sites
    conservative = generate_conservative(wt_seq, rng)
    for name, seq, meta in conservative:
        all_records.append((name, seq))
        metadata.append({
            "name": name, "class": meta["class"], "phenotype": meta["phenotype"],
            "n_mutations": meta["n_mutations"], "length_bp": len(seq),
            "gc": f"{gc_fraction(seq):.4f}", "source": meta["source"],
            "host_change": "", "notes": "same site, different chemistry",
        })
    print(f"Conservative controls: {len(conservative)}")

    # Write nucleotide FASTA
    nuc_path = args.outdir / "controls.fasta"
    write_fasta(nuc_path, all_records)

    # Write protein FASTA
    aa_records = [(name, translate(seq)) for name, seq in all_records]
    aa_path = args.outdir / "controls_aa.fasta"
    write_fasta(aa_path, aa_records)

    # Write metadata TSV
    tsv_path = args.outdir / "controls.tsv"
    fieldnames = ["name", "class", "phenotype", "n_mutations", "length_bp",
                  "gc", "source", "host_change", "notes"]
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(metadata)

    # Summary
    print()
    print("=" * 60)
    print("CONTROL ARM")
    print("=" * 60)
    print(f"  wild type          1")
    print(f"  known mutants      {len(known)}")
    print(f"  random controls    {n_random_total}")
    print(f"  truncations        {len(truncations)}")
    print(f"  synonymous         {len(synonymous)}")
    print(f"  conservative       {len(conservative)}")
    print(f"  total              {len(all_records)}")
    print()
    print("  Edit distances (random):")
    for d in edit_distances:
        n_known_at_d = sum(1 for _, _, m in known if m["n_mutations"] == d)
        n_rand_at_d = 0 if d == 0 else args.n_random
        print(f"    d={d:<4}  known={n_known_at_d}  random={n_rand_at_d}")
    print()
    print(f"  {nuc_path}")
    print(f"  {aa_path}")
    print(f"  {tsv_path}")
    print("=" * 60)

    return 0


if __name__ == "__main__":
    sys.exit(main())
