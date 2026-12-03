#!/usr/bin/env python3
"""Dereplicate a genome set by whole-genome ANI and pick representatives.

SEA-PHAGES holds many near-identical isolates of popular phages, so a raw
genome count badly overstates corpus diversity. This step collapses them and
produces the post-dereplication number that belongs in the thesis.

Method
------
skani computes whole-genome ANI; genomes are then grouped by single-linkage at
the MIUViG species-level thresholds for viral OTUs -- **95% ANI over 85%
alignment fraction** (Roux et al. 2019, Nat Biotechnol, MIUViG standard). One
representative is kept per group, preferring annotated genomes and then the
longest.

MMseqs2 is deliberately not used here. It clusters by local alignment, which
answers a different question than whole-genome ANI; skani is built for this.

The holdout subtlety
--------------------
Holding out BPs alone does not prevent leakage. If a 99%-identical G1 sibling
stays in the training set, the model has effectively seen BPs. So the whole ANI
component containing BPs is flagged `is_holdout`, and the split step must drop
all of it -- not just BPs. The report prints how many genomes that is.

Usage (from repo root, inside the mycoevo-bio env):
    python scripts/corpus/dereplicate.py --set-name myco --threads 16
    python scripts/corpus/dereplicate.py --set-name clusterG --ani 97 --min-af 90
"""

from __future__ import annotations

import argparse
import logging
import shutil
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INTERIM = REPO_ROOT / "data" / "interim"
DEFAULT_METADATA = DEFAULT_INTERIM / "phagesdb_sequenced.tsv"

# MIUViG species-level vOTU thresholds (Roux et al. 2019).
DEFAULT_ANI = 95.0
DEFAULT_MIN_AF = 85.0

log = logging.getLogger("dereplicate")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--set-name", required=True, help="genome set label used by fetch_genomes.py")
    parser.add_argument("--interim-dir", type=Path, default=DEFAULT_INTERIM)
    parser.add_argument("--metadata", type=Path, default=DEFAULT_METADATA,
                        help="phagesdb table, used for the is_annotated preference")
    parser.add_argument("--ani", type=float, default=DEFAULT_ANI,
                        help=f"ANI%% threshold for collapsing (default: {DEFAULT_ANI}, MIUViG species level)")
    parser.add_argument("--min-af", type=float, default=DEFAULT_MIN_AF,
                        help=f"minimum alignment fraction%% (default: {DEFAULT_MIN_AF}, MIUViG)")
    parser.add_argument("--holdout", default="BPs",
                        help="phage whose entire ANI component is flagged as holdout (default: BPs)")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--skani-args", default="", help="extra flags passed through to skani triangle")
    parser.add_argument("--reuse-edges", action="store_true",
                        help="reuse an existing skani edge file instead of recomputing")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def run_skani(file_list: Path, out_path: Path, args: argparse.Namespace) -> None:
    """Run `skani triangle` in sparse edge-list mode."""
    if not shutil.which("skani"):
        raise RuntimeError(
            "skani not found on PATH. It is in env/mycoevo-bio.yml -- rebuild or update the env "
            "with: sbatch slurm/00_build_envs.sbatch"
        )

    # Screen below the ANI threshold so skani does less work, and let it apply
    # the alignment-fraction floor too. Both are re-checked in Python, because
    # relying on a tool's filter semantics matching ours is how silent errors
    # get in.
    cmd = [
        "skani", "triangle",
        "-l", str(file_list),
        "-o", str(out_path),
        "-t", str(args.threads),
        "-E",                              # sparse edge list rather than a full matrix
        "-s", str(args.ani),               # ANI screen
        "--min-af", str(args.min_af),
    ]
    if args.skani_args:
        cmd.extend(args.skani_args.split())

    log.info("running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("skani stderr:\n%s", result.stderr[-4000:])
        raise RuntimeError(f"skani exited {result.returncode}")
    if result.stderr.strip():
        log.debug("skani stderr: %s", result.stderr[-1000:])


def read_edges(path: Path, ani: float, min_af: float) -> pd.DataFrame:
    """Read a skani edge list, resolving columns by NAME rather than position.

    skani's column order has changed between releases, so positional parsing is
    fragile. Anything unexpected is reported with the real header instead of
    silently mis-reading a column.
    """
    if path.stat().st_size == 0:
        log.warning("skani produced an empty edge file: no pair met the thresholds")
        return pd.DataFrame(columns=["a", "b", "ani", "af"])

    edges = pd.read_csv(path, sep="\t")
    log.debug("skani columns: %s", list(edges.columns))

    def find(*candidates: str) -> str:
        lowered = {c.lower(): c for c in edges.columns}
        for cand in candidates:
            if cand.lower() in lowered:
                return lowered[cand.lower()]
        raise RuntimeError(
            f"could not find a column among {candidates} in {path.name}. "
            f"Actual header: {list(edges.columns)}"
        )

    ref_col = find("Ref_file", "Ref_name", "Ref")
    qry_col = find("Query_file", "Query_name", "Query")
    ani_col = find("ANI")
    af_ref = find("Align_fraction_ref", "Align_fraction_reference")
    af_qry = find("Align_fraction_query")

    out = pd.DataFrame({
        "a": edges[ref_col].map(stem),
        "b": edges[qry_col].map(stem),
        "ani": pd.to_numeric(edges[ani_col], errors="coerce"),
        # Use the SMALLER of the two alignment fractions: a short genome fully
        # contained in a long one has a high AF on one side only, and calling
        # that a duplicate would collapse genuinely distinct genomes.
        "af": pd.concat([
            pd.to_numeric(edges[af_ref], errors="coerce"),
            pd.to_numeric(edges[af_qry], errors="coerce"),
        ], axis=1).min(axis=1),
    })

    out = out[out["a"] != out["b"]].dropna(subset=["ani", "af"])
    before = len(out)
    out = out[(out["ani"] >= ani) & (out["af"] >= min_af)]
    log.info("edges: %d reported by skani, %d above ANI>=%.1f and AF>=%.1f",
             before, len(out), ani, min_af)
    return out


def stem(value: str) -> str:
    """Phage name from a skani file path or sequence name."""
    text = str(value).strip()
    # A sequence name carries our normalized header, whose first token is the
    # phage name; a file path ends in <name>.fasta.
    if "/" in text or text.endswith(".fasta") or text.endswith(".fna"):
        return Path(text).name.rsplit(".", 1)[0]
    return text.split()[0]


class UnionFind:
    """Single-linkage grouping. Small enough not to warrant a dependency."""

    def __init__(self, items: list[str]) -> None:
        self.parent = {item: item for item in items}

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        # Path compression, so repeated lookups stay cheap on long chains.
        while self.parent[item] != root:
            self.parent[item], item = root, self.parent[item]
        return root

    def union(self, left: str, right: str) -> None:
        lroot, rroot = self.find(left), self.find(right)
        if lroot != rroot:
            self.parent[rroot] = lroot


def pick_representatives(manifest: pd.DataFrame, edges: pd.DataFrame, holdout: str) -> pd.DataFrame:
    """Group by single linkage and choose one representative per group."""
    names = manifest["phage_name"].tolist()
    known = set(names)
    uf = UnionFind(names)

    skipped = 0
    for _, edge in edges.iterrows():
        if edge["a"] in known and edge["b"] in known:
            uf.union(edge["a"], edge["b"])
        else:
            skipped += 1
    if skipped:
        # Expected only if the edge file is stale relative to the manifest.
        log.warning("%d edges referenced genomes not in the manifest and were ignored", skipped)

    manifest = manifest.copy()
    manifest["component"] = [uf.find(n) for n in manifest["phage_name"]]

    annotated = manifest.get("is_annotated")
    if annotated is None:
        manifest["is_annotated"] = False
    manifest["is_annotated"] = manifest["is_annotated"].fillna(False).astype(bool)

    # Prefer an annotated genome, then the longest. The holdout phage always
    # wins its own component so it survives dereplication and can be removed
    # deliberately rather than by accident.
    manifest["_rank"] = list(zip(
        (manifest["phage_name"] == holdout).astype(int),
        manifest["is_annotated"].astype(int),
        manifest["observed_length"].fillna(0).astype(int),
    ))

    reps = (
        manifest.sort_values("_rank", ascending=False)
        .groupby("component", sort=False)
        .head(1)[["component", "phage_name"]]
        .rename(columns={"phage_name": "representative"})
    )
    manifest = manifest.merge(reps, on="component", how="left")
    manifest["is_representative"] = manifest["phage_name"] == manifest["representative"]

    sizes = manifest.groupby("component")["phage_name"].transform("size")
    manifest["component_size"] = sizes

    # Flag the holdout's entire component, not just the holdout genome.
    if holdout in set(manifest["phage_name"]):
        holdout_component = manifest.loc[manifest["phage_name"] == holdout, "component"].iloc[0]
        manifest["is_holdout"] = manifest["component"] == holdout_component
    else:
        log.warning("holdout %s is not in this genome set", holdout)
        manifest["is_holdout"] = False

    return manifest.drop(columns=["_rank"])


def write_representative_fasta(derep: pd.DataFrame, combined: Path, out_path: Path) -> int:
    """Copy only representative records out of the combined multi-FASTA."""
    keep = set(derep.loc[derep["is_representative"], "phage_name"])
    written = 0
    with combined.open() as src, out_path.open("w") as dst:
        emit = False
        for line in src:
            if line.startswith(">"):
                emit = line[1:].split()[0] in keep
                written += emit
            if emit:
                dst.write(line)
    return written


def report(derep: pd.DataFrame, args: argparse.Namespace) -> None:
    reps = derep[derep["is_representative"]]
    total_bp = derep["observed_length"].sum()
    rep_bp = reps["observed_length"].sum()

    print()
    print("=" * 68)
    print(f"DEREPLICATION -- set '{args.set_name}'")
    print(f"thresholds: ANI >= {args.ani}%, alignment fraction >= {args.min_af}% (MIUViG vOTU)")
    print("=" * 68)
    print(f"  genomes in                {len(derep):>6}   {total_bp / 1e6:>8.1f} Mbp")
    print(f"  representatives out       {len(reps):>6}   {rep_bp / 1e6:>8.1f} Mbp")
    redundancy = 100 * (1 - len(reps) / len(derep)) if len(derep) else 0
    print(f"  collapsed                 {redundancy:>5.1f}%   "
          f"{(total_bp - rep_bp) / 1e6:>8.1f} Mbp removed")
    print()
    print(f"  EFFECTIVE CORPUS: ~{rep_bp / 1e6:.1f}M tokens  <- quote this, not the raw count")
    print()

    multi = derep[derep["component_size"] > 1]
    print(f"  genomes in multi-member groups: {len(multi)} across "
          f"{multi['component'].nunique()} groups")
    biggest = (
        derep.groupby(["component", "representative"])
        .size().reset_index(name="n").sort_values("n", ascending=False).head(8)
    )
    if len(biggest) and biggest["n"].iloc[0] > 1:
        print("  largest groups (representative: members):")
        for _, r in biggest.iterrows():
            if r["n"] > 1:
                print(f"    {r['representative']:<22} {r['n']:>4}")

    holdout = derep[derep["is_holdout"]]
    print()
    if len(holdout):
        print(f"  HOLDOUT -- {args.holdout}'s ANI component has {len(holdout)} genome(s):")
        members = sorted(holdout["phage_name"])
        print(f"    {', '.join(members[:15])}{' ...' if len(members) > 15 else ''}")
        if len(holdout) > 1:
            print(f"    All {len(holdout)} must be removed from training, not just {args.holdout},")
            print("    or a near-identical sibling leaks the target into the training set.")
    else:
        print(f"  HOLDOUT -- {args.holdout} not present in this set")
    print("=" * 68)
    print()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    manifest_path = args.interim_dir / f"{args.set_name}.manifest.tsv"
    combined_path = args.interim_dir / f"{args.set_name}.fasta"
    if not manifest_path.exists():
        log.error("%s not found -- run fetch_genomes.py --set-name %s first", manifest_path, args.set_name)
        return 1

    manifest = pd.read_csv(manifest_path, sep="\t")
    log.info("manifest: %d genomes", len(manifest))

    # is_annotated drives representative choice but lives in the metadata table.
    if args.metadata.exists():
        meta = pd.read_csv(args.metadata, sep="\t", usecols=["phage_name", "is_annotated"])
        manifest = manifest.merge(meta, on="phage_name", how="left")
    else:
        log.warning("%s not found; representative choice falls back to length only", args.metadata)
        manifest["is_annotated"] = False

    if len(manifest) < 2:
        log.error("need at least 2 genomes to dereplicate")
        return 1

    # skani takes a file of paths, one genome per line.
    file_list = args.interim_dir / f"{args.set_name}.skani_input.txt"
    paths = [str(REPO_ROOT / p) for p in manifest["path"]]
    missing = [p for p in paths if not Path(p).exists()]
    if missing:
        log.error("%d genome files from the manifest are missing, e.g. %s", len(missing), missing[:3])
        return 1
    file_list.write_text("\n".join(paths) + "\n")

    edge_path = args.interim_dir / f"{args.set_name}.skani_edges.tsv"
    if args.reuse_edges and edge_path.exists():
        log.info("reusing %s", edge_path)
    else:
        run_skani(file_list, edge_path, args)

    edges = read_edges(edge_path, args.ani, args.min_af)
    derep = pick_representatives(manifest, edges, args.holdout)

    out_cols = [
        "phage_name", "cluster", "subcluster", "host_genus", "observed_length",
        "is_annotated", "component", "component_size", "representative",
        "is_representative", "is_holdout",
    ]
    out_cols = [c for c in out_cols if c in derep.columns]
    derep_path = args.interim_dir / f"{args.set_name}.derep.tsv"
    derep[out_cols].sort_values(["component_size", "component", "phage_name"], ascending=[False, True, True]) \
        .to_csv(derep_path, sep="\t", index=False)
    log.info("wrote %s", derep_path)

    if combined_path.exists():
        rep_fasta = args.interim_dir / f"{args.set_name}.derep.fasta"
        n = write_representative_fasta(derep, combined_path, rep_fasta)
        log.info("wrote %s (%d records)", rep_fasta, n)
    else:
        log.warning("%s not found; skipping representative FASTA", combined_path)

    report(derep, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
