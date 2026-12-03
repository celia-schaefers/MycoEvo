#!/usr/bin/env python3
"""Extract a small representative subset of control AA sequences for AF2 testing."""

import csv
import sys

controls_tsv = "data/reference/controls/controls.tsv"
controls_aa = "data/reference/controls/controls_aa.fasta"
outpath = sys.argv[1] if len(sys.argv) > 1 else "data/reference/controls/controls_aa_subset.fasta"

# Pick: all known_mutants + WT + 5 random controls
wanted_classes = {"wild_type", "known_mutant"}
n_random = 5

meta = {}
with open(controls_tsv) as f:
    for r in csv.DictReader(f, delimiter="\t"):
        meta[r["name"]] = r["class"]

# Parse AA fasta
records = []
header, chunks = None, []
with open(controls_aa) as f:
    for line in f:
        line = line.rstrip("\n")
        if line.startswith(">"):
            if header:
                records.append((header, "".join(chunks)))
            header = line[1:].split()[0]
            chunks = []
        else:
            chunks.append(line)
    if header:
        records.append((header, "".join(chunks)))

selected = []
random_count = 0
for name, seq in records:
    cls = meta.get(name, "")
    if cls in wanted_classes:
        selected.append((name, seq))
    elif cls == "random_control" and random_count < n_random:
        selected.append((name, seq))
        random_count += 1

with open(outpath, "w") as f:
    for name, seq in selected:
        f.write(f">{name}\n{seq}\n")

print(f"Selected {len(selected)} sequences -> {outpath}")
for name, _ in selected:
    print(f"  {name} ({meta.get(name, '?')})")
