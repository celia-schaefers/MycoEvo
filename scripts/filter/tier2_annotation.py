#!/usr/bin/env python3
"""Tier 2 filters — annotation-based checks (seconds per candidate).

Translates each candidate to amino acid, runs MMseqs2 against a reference
database of known phage tail spike proteins, and filters on identity + coverage.

Prerequisites:
    - MMseqs2 in $PATH (conda env mycoevo-bio)
    - Reference DB built from WT gp22 + known tail spike homologs

Usage:
    python -I scripts/filter/tier2_annotation.py \
        --candidates results/filter/tier1_sequence/tier1_pass.fasta \
        --ref-db data/interim/tailspike_db/tailspike \
        --config config/project.yaml \
        --outdir results/filter/tier2_annotation
"""

import argparse
import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def translate(nuc_seq, frame=0):
    """Translate nucleotide to amino acid (standard code, first frame by default)."""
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


def write_fasta(path, records):
    with open(path, "w") as fh:
        for name, seq in records:
            fh.write(f">{name}\n")
            for i in range(0, len(seq), 80):
                fh.write(seq[i : i + 80] + "\n")


def build_ref_db(ref_fasta, db_path):
    """Build MMseqs2 DB from a reference FASTA if it doesn't exist."""
    if os.path.exists(db_path):
        return
    os.makedirs(os.path.dirname(db_path), exist_ok=True)
    subprocess.run(
        ["mmseqs", "createdb", ref_fasta, db_path],
        check=True, capture_output=True, text=True,
    )


def run_mmseqs_search(query_fasta, ref_db, outdir, min_id, min_cov, threads=4):
    """Run MMseqs2 easy-search and return parsed hits as list of dicts."""
    os.makedirs(outdir, exist_ok=True)
    result_path = os.path.join(outdir, "mmseqs_results.tsv")

    with tempfile.TemporaryDirectory() as tmpdir:
        cmd = [
            "mmseqs", "easy-search",
            query_fasta, ref_db, result_path, tmpdir,
            "--min-seq-id", str(min_id),
            "-c", str(min_cov),
            "--cov-mode", "0",
            "--threads", str(threads),
            "--format-output",
            "query,target,pident,alnlen,qlen,tlen,qcov,tcov,evalue,bits",
        ]
        subprocess.run(cmd, check=True, capture_output=True, text=True)

    hits = {}
    if os.path.exists(result_path):
        with open(result_path) as fh:
            for line in fh:
                parts = line.strip().split("\t")
                if len(parts) < 10:
                    continue
                query = parts[0]
                hit = {
                    "target": parts[1],
                    "pident": float(parts[2]),
                    "alnlen": int(parts[3]),
                    "qlen": int(parts[4]),
                    "tlen": int(parts[5]),
                    "qcov": float(parts[6]),
                    "tcov": float(parts[7]),
                    "evalue": float(parts[8]),
                    "bits": float(parts[9]),
                }
                if query not in hits or hit["bits"] > hits[query]["bits"]:
                    hits[query] = hit
    return hits


def run_tier2(candidates_path, ref_db, config, outdir, threads=4):
    """Run tier-2 annotation filter. Returns (pass_records, fail_records, stats)."""
    os.makedirs(outdir, exist_ok=True)

    t2 = config["filters"]["tier2_annotation"]
    min_id = t2.get("min_identity", 0.30)
    min_cov = t2.get("min_coverage", 0.50)
    require_hit = t2.get("require_tailspike_hit", True)

    # Translate candidates to protein
    nuc_records = list(parse_fasta(candidates_path))
    prot_path = os.path.join(outdir, "candidates_aa.fasta")
    prot_records = [(name, translate(seq)) for name, seq in nuc_records]
    write_fasta(prot_path, prot_records)

    # Run search
    hits = run_mmseqs_search(prot_path, ref_db, outdir, min_id, min_cov, threads)

    # Classify
    nuc_by_name = {name: seq for name, seq in nuc_records}
    pass_records = []
    fail_records = []
    rows = []

    for name, nuc_seq in nuc_records:
        hit = hits.get(name)
        if hit and (not require_hit or hit["pident"] >= min_id):
            passed = True
            reason = "ok"
            pident = hit["pident"]
            target = hit["target"]
            evalue = hit["evalue"]
        else:
            passed = False
            reason = "no_tailspike_hit" if not hit else f"low_identity_{hit['pident']:.3f}"
            pident = hit["pident"] if hit else 0.0
            target = hit["target"] if hit else ""
            evalue = hit["evalue"] if hit else float("inf")

        rec = {
            "name": name,
            "best_target": target,
            "pident": f"{pident:.4f}",
            "evalue": f"{evalue:.2e}",
            "tier2_pass": passed,
            "tier2_reason": reason,
        }
        rows.append(rec)
        if passed:
            pass_records.append((name, nuc_seq))
        else:
            fail_records.append((name, nuc_seq))

    # Write outputs
    write_fasta(os.path.join(outdir, "tier2_pass.fasta"), pass_records)
    write_fasta(os.path.join(outdir, "tier2_fail.fasta"), fail_records)

    tsv_path = os.path.join(outdir, "tier2_summary.tsv")
    fieldnames = ["name", "best_target", "pident", "evalue", "tier2_pass", "tier2_reason"]
    with open(tsv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    n_pass = len(pass_records)
    stats = {"total": total, "pass": n_pass, "fail": total - n_pass,
             "pass_rate": n_pass / total if total else 0}
    return pass_records, fail_records, stats


def main():
    parser = argparse.ArgumentParser(description="Tier-2 annotation filter")
    parser.add_argument("--candidates", required=True,
                        help="FASTA from tier-1 pass (nucleotide)")
    parser.add_argument("--ref-db", required=True,
                        help="MMseqs2 DB of known tail spike proteins")
    parser.add_argument("--config", default="config/project.yaml")
    parser.add_argument("--outdir", default="results/filter/tier2_annotation")
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()

    cfg = load_config(args.config)
    _, _, stats = run_tier2(args.candidates, args.ref_db, cfg, args.outdir, args.threads)

    print(f"Tier 2: {stats['pass']}/{stats['total']} pass "
          f"({stats['pass_rate']:.1%}), {stats['fail']} rejected")
    print(f"Output: {args.outdir}/")


if __name__ == "__main__":
    main()
