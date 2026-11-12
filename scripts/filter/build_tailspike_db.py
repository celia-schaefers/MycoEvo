#!/usr/bin/env python3
"""Build the MMseqs2 reference database for tier-2 annotation filtering.

Collects tail spike / tail fiber protein sequences from:
  1. WT gp22 from BPs (data/interim/reference/gp22_aa.fasta)
  2. Known tail spike homologs from phage annotation databases

The resulting DB is what tier2_annotation.py searches against to confirm that
a candidate still encodes something recognizable as a tail spike protein.

Usage:
    python -I scripts/filter/build_tailspike_db.py \
        --wt-aa data/interim/reference/gp22_aa.fasta \
        --extra-fasta data/interim/tailspike_homologs.fasta \
        --outdir data/interim/tailspike_db
"""

import argparse
import os
import subprocess
import sys


def parse_fasta(path):
    header, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:].strip()
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


def build_db(wt_aa, extra_fastas, outdir):
    os.makedirs(outdir, exist_ok=True)

    combined = os.path.join(outdir, "tailspike_ref.fasta")
    n = 0
    with open(combined, "w") as out:
        # WT gp22
        if wt_aa and os.path.exists(wt_aa):
            for hdr, seq in parse_fasta(wt_aa):
                if not hdr.startswith(">"):
                    hdr = ">" + hdr
                out.write(f"{hdr}\n{seq}\n")
                n += 1

        # Additional homologs
        for fasta in extra_fastas:
            if os.path.exists(fasta):
                for hdr, seq in parse_fasta(fasta):
                    if not hdr.startswith(">"):
                        hdr = ">" + hdr
                    out.write(f"{hdr}\n{seq}\n")
                    n += 1

    if n == 0:
        print("No sequences found — DB not built", file=sys.stderr)
        return

    db_prefix = os.path.join(outdir, "tailspike")
    subprocess.run(
        ["mmseqs", "createdb", combined, db_prefix],
        check=True,
    )
    print(f"Built MMseqs2 DB from {n} sequences: {db_prefix}")


def main():
    parser = argparse.ArgumentParser(description="Build tail spike reference DB")
    parser.add_argument("--wt-aa", default="data/interim/reference/gp22_aa.fasta",
                        help="WT gp22 amino acid FASTA")
    parser.add_argument("--extra-fasta", nargs="*", default=[],
                        help="Additional FASTA files of tail spike homologs")
    parser.add_argument("--outdir", default="data/interim/tailspike_db")
    args = parser.parse_args()
    build_db(args.wt_aa, args.extra_fasta, args.outdir)


if __name__ == "__main__":
    main()
