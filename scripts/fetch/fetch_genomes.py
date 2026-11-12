#!/usr/bin/env python3
"""Download genome FASTAs for a selected set of phages from phagesdb.

Selects rows from the table written by fetch_metadata.py, downloads each
phage's FASTA, verifies the sequence length against the length phagesdb
reports, and writes a checksummed manifest plus a combined multi-FASTA for
downstream clustering.

Downloads are skipped if a valid file already exists, so the script is safe to
re-run after an interruption or a partial job.

Usage (from repo root, inside the mycoevo-bio env):
    # Cluster G, the BPs cluster
    python scripts/fetch/fetch_genomes.py --cluster G --set-name clusterG

    # Full Mycobacterium corpus for domain adaptation
    python scripts/fetch/fetch_genomes.py --host-genus Mycobacterium --set-name myco

    # An explicit list (one name per line)
    python scripts/fetch/fetch_genomes.py --names-file my_phages.txt --set-name custom
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phagesdb  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_TABLE = REPO_ROOT / "data" / "interim" / "phagesdb_sequenced.tsv"
DEFAULT_RAW = REPO_ROOT / "data" / "raw" / "genomes"
DEFAULT_INTERIM = REPO_ROOT / "data" / "interim"

# Reject a download whose sequence length differs from the reported length by
# more than this fraction. Catches truncated transfers and the occasional
# metadata/sequence mismatch in the database.
LENGTH_TOLERANCE = 0.01

log = logging.getLogger("fetch_genomes")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE, help="metadata TSV from fetch_metadata.py")
    parser.add_argument("--set-name", required=True, help="label for this genome set, used in output filenames")
    parser.add_argument("--raw-dir", type=Path, default=DEFAULT_RAW, help="where individual FASTAs are stored")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_INTERIM, help="where the combined FASTA and manifest go")

    sel = parser.add_argument_group("selection (combined with AND)")
    sel.add_argument("--cluster", help="keep only this cluster, e.g. G")
    sel.add_argument("--subcluster", help="keep only this subcluster, e.g. G1")
    sel.add_argument("--host-genus", help="keep only this host genus, e.g. Mycobacterium")
    sel.add_argument("--names-file", type=Path, help="file of phage names, one per line")
    sel.add_argument("--annotated-only", action="store_true", help="keep only phages flagged is_annotated")
    sel.add_argument("--min-length", type=int, default=1, help="minimum genome_length in bp (default: 1)")
    sel.add_argument("--max-length", type=int, help="maximum genome_length in bp")

    parser.add_argument("--limit", type=int, help="stop after N genomes (for a smoke test)")
    parser.add_argument("--dry-run", action="store_true", help="report the selection and exit without downloading")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def select(df: pd.DataFrame, args: argparse.Namespace) -> pd.DataFrame:
    """Apply every selection filter client-side and log what each one removed."""
    n0 = len(df)
    log.info("starting from %d sequenced phages", n0)

    def narrow(frame: pd.DataFrame, mask: pd.Series, label: str) -> pd.DataFrame:
        kept = frame[mask]
        log.info("  %-28s %5d -> %5d", label, len(frame), len(kept))
        return kept

    if args.names_file:
        names = {ln.strip() for ln in args.names_file.read_text().splitlines() if ln.strip()}
        df = narrow(df, df["phage_name"].isin(names), f"names-file ({len(names)} names)")
        missing = names - set(df["phage_name"])
        if missing:
            # Usually these are isolated-but-unsequenced phages from a roster.
            log.warning("%d requested names are not in the sequenced set, e.g. %s",
                        len(missing), ", ".join(sorted(missing)[:8]))

    if args.cluster:
        df = narrow(df, df["cluster"] == args.cluster, f"cluster == {args.cluster}")
    if args.subcluster:
        df = narrow(df, df["subcluster"] == args.subcluster, f"subcluster == {args.subcluster}")
    if args.host_genus:
        df = narrow(df, df["host_genus"] == args.host_genus, f"host_genus == {args.host_genus}")
    if args.annotated_only:
        df = narrow(df, df["is_annotated"].fillna(False).astype(bool), "annotated only")

    df = narrow(df, df["fasta_file"].notna(), "has a FASTA URL")

    lengths = pd.to_numeric(df["genome_length"], errors="coerce")
    df = narrow(df, lengths.notna() & (lengths >= args.min_length), f"length >= {args.min_length}")
    if args.max_length:
        lengths = pd.to_numeric(df["genome_length"], errors="coerce")
        df = narrow(df, lengths <= args.max_length, f"length <= {args.max_length}")

    df = df.sort_values("phage_name").reset_index(drop=True)
    if args.limit:
        df = df.head(args.limit)
        log.info("  %-28s %5d (--limit)", "truncated", len(df))

    log.info("selected %d of %d genomes", len(df), n0)
    return df


def read_fasta_seq(path: Path) -> tuple[str, str]:
    """Return (header, concatenated sequence) from a single-record FASTA."""
    header = ""
    chunks: list[str] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if header:
                # phagesdb genome FASTAs are single-record; more than one means
                # something unexpected, so stop rather than silently merge.
                break
            header = line[1:]
        else:
            chunks.append(line)
    return header, "".join(chunks)


def download_one(session, row: pd.Series, raw_dir: Path) -> dict | None:
    """Download one genome, verifying length. Returns a manifest row, or None."""
    name = row["phage_name"]
    dest = raw_dir / f"{name}.fasta"
    expected = int(row["genome_length"])

    if dest.exists():
        _, seq = read_fasta_seq(dest)
        if seq and abs(len(seq) - expected) <= expected * LENGTH_TOLERANCE:
            log.debug("%s already present (%d bp)", name, len(seq))
            return manifest_row(name, row, dest, seq)
        log.info("%s present but length mismatch -- re-downloading", name)

    url = row["fasta_file"]
    try:
        response = session.get(url, timeout=120)
        response.raise_for_status()
    except Exception as exc:
        log.error("%s: download failed (%s)", name, exc)
        return None

    dest.write_text(response.text)
    _, seq = read_fasta_seq(dest)

    if not seq:
        log.error("%s: no sequence parsed from %s", name, url)
        dest.unlink(missing_ok=True)
        return None

    if abs(len(seq) - expected) > expected * LENGTH_TOLERANCE:
        log.error("%s: got %d bp, phagesdb reports %d bp -- rejecting", name, len(seq), expected)
        dest.unlink(missing_ok=True)
        return None

    return manifest_row(name, row, dest, seq)


def manifest_row(name: str, row: pd.Series, path: Path, seq: str) -> dict:
    gc = sum(seq.upper().count(base) for base in "GC")
    return {
        "phage_name": name,
        "cluster": row.get("cluster"),
        "subcluster": row.get("subcluster"),
        "host_genus": row.get("host_genus"),
        "path": str(path.relative_to(REPO_ROOT)),
        "observed_length": len(seq),
        "reported_length": int(row["genome_length"]),
        "observed_gc_percent": round(100.0 * gc / len(seq), 2) if seq else None,
        "reported_gc_percent": row.get("gcpercent"),
        "sha256": hashlib.sha256(seq.upper().encode()).hexdigest(),
        "source_url": row.get("fasta_file"),
    }


def write_combined(manifest: pd.DataFrame, out_path: Path) -> None:
    """Write one multi-FASTA with normalized, parseable headers."""
    with out_path.open("w") as handle:
        for _, row in manifest.iterrows():
            _, seq = read_fasta_seq(REPO_ROOT / row["path"])
            handle.write(
                f">{row['phage_name']} cluster={row['cluster']} "
                f"subcluster={row['subcluster']} length={row['observed_length']}\n"
            )
            for i in range(0, len(seq), 70):
                handle.write(seq[i : i + 70] + "\n")
    log.info("wrote %s (%d records)", out_path, len(manifest))


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )

    if not args.table.exists():
        log.error("metadata table %s not found -- run fetch_metadata.py first", args.table)
        return 1

    df = pd.read_csv(args.table, sep="\t")
    selected = select(df, args)

    if selected.empty:
        log.error("selection is empty -- nothing to download")
        return 1

    if args.dry_run:
        print()
        print(selected[["phage_name", "cluster", "subcluster", "host_genus", "genome_length"]].to_string(index=False))
        print(f"\n{len(selected)} genomes, {selected['genome_length'].sum() / 1e6:.2f} Mbp total")
        return 0

    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = phagesdb.make_session()

    rows: list[dict] = []
    failures: list[str] = []
    for i, (_, row) in enumerate(selected.iterrows(), start=1):
        result = download_one(session, row, args.raw_dir)
        if result:
            rows.append(result)
        else:
            failures.append(row["phage_name"])
        if i % 25 == 0 or i == len(selected):
            log.info("progress: %d/%d (%d failed)", i, len(selected), len(failures))

    if not rows:
        log.error("every download failed")
        return 1

    manifest = pd.DataFrame(rows)
    manifest_path = args.out_dir / f"{args.set_name}.manifest.tsv"
    manifest.to_csv(manifest_path, sep="\t", index=False)
    log.info("wrote %s", manifest_path)

    write_combined(manifest, args.out_dir / f"{args.set_name}.fasta")

    total_bp = manifest["observed_length"].sum()
    print()
    print(f"set '{args.set_name}': {len(manifest)} genomes, {total_bp / 1e6:.2f} Mbp "
          f"(~{total_bp / 1e6:.1f}M tokens before dereplication)")
    if failures:
        print(f"FAILED ({len(failures)}): {', '.join(failures[:20])}")
        if len(failures) > 20:
            print(f"  ... and {len(failures) - 20} more")
    return 0


if __name__ == "__main__":
    sys.exit(main())
