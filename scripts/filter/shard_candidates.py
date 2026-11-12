#!/usr/bin/env python3
"""Split a candidate FASTA into fixed-size shards for SLURM array jobs.

Usage:
    python -I scripts/filter/shard_candidates.py \
        --input data/interim/candidates.fasta \
        --outdir data/interim/shards \
        --shard-size 500
"""

import argparse
import os


def parse_fasta_blocks(path):
    """Yield (header_line, sequence_lines) blocks."""
    header = None
    lines = []
    with open(path) as fh:
        for line in fh:
            if line.startswith(">"):
                if header is not None:
                    yield header, lines
                header = line
                lines = []
            else:
                lines.append(line)
    if header is not None:
        yield header, lines


def shard(input_path, outdir, shard_size):
    os.makedirs(outdir, exist_ok=True)

    shard_idx = 0
    count = 0
    fh = None

    for header, seq_lines in parse_fasta_blocks(input_path):
        if count % shard_size == 0:
            if fh is not None:
                fh.close()
            shard_path = os.path.join(outdir, f"shard_{shard_idx}.fasta")
            fh = open(shard_path, "w")
            shard_idx += 1

        fh.write(header)
        for sl in seq_lines:
            fh.write(sl)
        count += 1

    if fh is not None:
        fh.close()

    print(f"Split {count} candidates into {shard_idx} shards of up to {shard_size}")
    print(f"  Output: {outdir}/shard_0.fasta .. shard_{shard_idx - 1}.fasta")
    print(f"  Submit: sbatch --array=0-{shard_idx - 1} slurm/03_cascade_cpu.sbatch")
    return shard_idx


def main():
    parser = argparse.ArgumentParser(description="Shard FASTA for SLURM arrays")
    parser.add_argument("--input", required=True)
    parser.add_argument("--outdir", default="data/interim/shards")
    parser.add_argument("--shard-size", type=int, default=500)
    args = parser.parse_args()
    shard(args.input, args.outdir, args.shard_size)


if __name__ == "__main__":
    main()
