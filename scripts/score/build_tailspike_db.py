#!/usr/bin/env python3
"""Build the MMseqs2 reference database for tier-2 annotation filtering.

The tier-2 filter checks whether a candidate protein hits a known tail spike
at the configured identity and coverage thresholds. This script builds the
reference DB from:
  1. The WT BPs gp22 protein (always included)
  2. Optionally, homologs from related phages (cluster G tail spikes,
     Muddy gp24, etc.)

A minimal DB with just WT gp22 is sufficient for the control-arm baseline:
functional mutants should still hit WT above the thresholds, while random
scrambles should not.

Usage (from repo root, inside mycoevo-bio env):
    python -I scripts/score/build_tailspike_db.py
    python -I scripts/score/build_tailspike_db.py \
        --extra-fasta data/reference/cluster_g_tailspikes.faa
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_WT_FAA = REPO_ROOT / "data" / "reference" / "BPs_gp22.faa"
DEFAULT_DB_DIR = REPO_ROOT / "data" / "interim" / "tailspike_db"
DEFAULT_DB_NAME = "tailspike"


def parse_fasta(path):
    header, chunks = None, []
    with open(path) as fh:
        for line in fh:
            line = line.rstrip("\n")
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header = line[1:]
                chunks = []
            else:
                chunks.append(line)
    if header is not None:
        yield header, "".join(chunks)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--wt-faa", type=Path, default=DEFAULT_WT_FAA,
                        help="WT gp22 protein FASTA")
    parser.add_argument("--extra-fasta", type=Path, default=None,
                        help="additional tail spike homologs (protein FASTA)")
    parser.add_argument("--db-dir", type=Path, default=DEFAULT_DB_DIR)
    parser.add_argument("--db-name", default=DEFAULT_DB_NAME)
    args = parser.parse_args()

    if not shutil.which("mmseqs"):
        print("ERROR: mmseqs not found on PATH. Activate mycoevo-bio env first.",
              file=sys.stderr)
        return 1

    if not args.wt_faa.exists():
        print(f"ERROR: {args.wt_faa} not found — run fetch_reference.py first",
              file=sys.stderr)
        return 1

    os.makedirs(args.db_dir, exist_ok=True)

    # Combine reference sequences into one FASTA
    combined_path = args.db_dir / "tailspike_ref.faa"
    n_seqs = 0
    with open(combined_path, "w") as out:
        for header, seq in parse_fasta(args.wt_faa):
            out.write(f">{header}\n{seq}\n")
            n_seqs += 1

        if args.extra_fasta and args.extra_fasta.exists():
            for header, seq in parse_fasta(args.extra_fasta):
                out.write(f">{header}\n{seq}\n")
                n_seqs += 1

    print(f"Reference FASTA: {n_seqs} sequences in {combined_path}")

    # Build MMseqs2 DB
    db_path = args.db_dir / args.db_name
    cmd = ["mmseqs", "createdb", str(combined_path), str(db_path)]
    print(f"Running: {' '.join(cmd)}")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"ERROR: mmseqs createdb failed:\n{result.stderr}", file=sys.stderr)
        return 1

    print(f"MMseqs2 DB: {db_path}")
    print(f"  Use with: --ref-db {db_path}")

    # Verify the DB files exist
    expected = [f"{db_path}.dbtype", f"{db_path}_h.dbtype"]
    for path in expected:
        if os.path.exists(path):
            print(f"  OK: {path}")
        else:
            print(f"  MISSING: {path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
