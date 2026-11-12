#!/usr/bin/env python3
"""Pull phagesdb metadata for every sequenced phage and size the corpus.

Writes a flat table of all sequenced phages plus cluster/subcluster rosters,
then reports how many genomes are actually available per host genus and
cluster. Run this before fetch_genomes.py — it produces the table that script
selects from.

All filtering is client-side; see scripts/fetch/phagesdb.py for why.

Usage (from repo root, inside the mycoevo-bio env):
    python scripts/fetch/fetch_metadata.py
    python scripts/fetch/fetch_metadata.py --rosters G G1 G2 B C
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phagesdb  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "data" / "interim"

log = logging.getLogger("fetch_metadata")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=DEFAULT_OUT,
        help="where to write the metadata table and rosters (default: data/interim)",
    )
    parser.add_argument(
        "--rosters",
        nargs="*",
        default=["G", "G1"],
        help="cluster and subcluster names whose membership rosters to fetch. "
        "Single letters are treated as clusters, letter+digit as subclusters. "
        "(default: G G1)",
    )
    parser.add_argument(
        "--host-genus",
        default="Mycobacterium",
        help="host genus to summarize in the corpus report (default: Mycobacterium)",
    )
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def fetch_rosters(session, names: list[str], out_dir: Path) -> dict[str, list[str]]:
    """Fetch cluster/subcluster rosters and save each as a newline-delimited list."""
    roster_dir = out_dir / "rosters"
    roster_dir.mkdir(parents=True, exist_ok=True)
    rosters: dict[str, list[str]] = {}

    for name in names:
        # "G" is a cluster; "G1" is a subcluster. Anything with a digit is a
        # subcluster in phagesdb's naming scheme.
        kind = "subclusters" if any(ch.isdigit() for ch in name) else "clusters"
        try:
            record = phagesdb.fetch_roster(session, kind, name)
        except Exception as exc:
            log.warning("could not fetch %s %s: %s", kind[:-1], name, exc)
            continue

        members = sorted(record.get("phage_set") or [])
        rosters[name] = members

        label = f"{kind[:-1]}_{name}"
        (roster_dir / f"{label}.txt").write_text("\n".join(members) + "\n")
        log.info("%s: %d members (sequenced and unsequenced)", label, len(members))

        if kind == "clusters" and record.get("subclusters_set"):
            log.info("  subclusters: %s", ", ".join(record["subclusters_set"]))

    return rosters


def report_corpus(df: pd.DataFrame, rosters: dict[str, list[str]], host_genus: str) -> None:
    """Print the numbers that belong in the thesis methods section."""
    print()
    print("=" * 68)
    print("CORPUS SUMMARY")
    print("=" * 68)
    print(f"Sequenced phages in phagesdb:      {len(df):>6}")

    print()
    print("Top host genera:")
    for genus, n in df["host_genus"].value_counts().head(10).items():
        print(f"  {genus:<24} {n:>6}")

    sub = df[df["host_genus"] == host_genus]
    print()
    print(f"{host_genus} phages (sequenced):   {len(sub):>6}")
    with_length = sub["genome_length"].notna().sum()
    annotated = int(sub["is_annotated"].fillna(False).astype(bool).sum())
    print(f"  with genome_length set:          {with_length:>6}")
    print(f"  annotated:                       {annotated:>6}")

    total_bp = sub["genome_length"].dropna().sum()
    print(f"  total sequence:                  {total_bp / 1e6:>6.1f} Mbp")
    print(f"  ~tokens (1 bp = 1 token):        {total_bp / 1e6:>6.1f} M")
    print("  NOTE: this is the RAW count. Dereplicate at 95% ANI before")
    print("        quoting a corpus size -- SEA-PHAGES is highly redundant.")

    print()
    print(f"{host_genus} phages by cluster (top 15):")
    for cl, n in sub["cluster"].value_counts().head(15).items():
        print(f"  cluster {str(cl):<16} {n:>6}")

    for name, members in rosters.items():
        member_set = set(members)
        seqd = df[df["phage_name"].isin(member_set)]
        bp = seqd["genome_length"].dropna().sum()
        print()
        print(f"Roster {name}: {len(members)} members, {len(seqd)} sequenced, {bp / 1e6:.2f} Mbp")
        if len(seqd):
            print(f"  genome length: {seqd['genome_length'].min():.0f}-{seqd['genome_length'].max():.0f} bp")
            gc = pd.to_numeric(seqd["gcpercent"], errors="coerce").dropna()
            if len(gc):
                print(f"  GC%%: {gc.min():.1f}-{gc.max():.1f} (mean {gc.mean():.1f})")
    print("=" * 68)
    print()


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = phagesdb.make_session()

    log.info("fetching cluster/subcluster rosters: %s", ", ".join(args.rosters))
    rosters = fetch_rosters(session, args.rosters, args.out_dir)

    log.info("fetching the sequenced_phages collection")
    rows = [phagesdb.flatten_phage(rec) for rec in phagesdb.iter_collection(session, "sequenced_phages")]
    if not rows:
        log.error("no records returned -- aborting without writing output")
        return 1

    df = pd.DataFrame(rows).sort_values("phage_name").reset_index(drop=True)

    table_path = args.out_dir / "phagesdb_sequenced.tsv"
    df.to_csv(table_path, sep="\t", index=False)
    log.info("wrote %s (%d rows, %d columns)", table_path, len(df), df.shape[1])

    # Provenance for the methods section: what was pulled, and when.
    meta_path = args.out_dir / "phagesdb_sequenced.meta.json"
    meta_path.write_text(
        json.dumps(
            {
                "source": phagesdb.API_ROOT + "/sequenced_phages/",
                "retrieved_utc": pd.Timestamp.utcnow().isoformat(),
                "n_records": len(df),
                "rosters": {k: len(v) for k, v in rosters.items()},
                "note": "phagesdb ignores unknown query params; all filtering is client-side",
            },
            indent=2,
        )
        + "\n"
    )

    report_corpus(df, rosters, args.host_genus)
    return 0


if __name__ == "__main__":
    sys.exit(main())
