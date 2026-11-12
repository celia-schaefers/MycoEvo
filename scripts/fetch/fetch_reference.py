#!/usr/bin/env python3
"""Fetch the BPs reference genome and annotation, and extract the gp22 CDS.

Pulls two things and cross-checks them:
  * the genome FASTA from phagesdb (the same source as the training corpus)
  * the annotated GenBank record from NCBI (RefSeq NC_010762 / GenBank EU568876)

It then writes a table of every CDS, extracts the target gene, and prints a
YAML block to paste into config/project.yaml, filling the coordinate fields
that are currently null.

The two sources are independent deposits and can disagree. Any length or
sequence mismatch is reported loudly rather than silently preferred, because
coordinates taken from one and sequence from the other would be wrong in a way
that is very hard to notice downstream.

NCBI asks automated clients to identify themselves. Pass --ncbi-email or set
NCBI_EMAIL if you want to comply; it is left unset by default rather than
guessing an address.

Usage (from repo root, inside the mycoevo-bio env):
    python scripts/fetch/fetch_reference.py
    python scripts/fetch/fetch_reference.py --gene 22 --ncbi-email you@example.edu
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import pandas as pd
from Bio import SeqIO
from Bio.Seq import Seq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phagesdb  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REF = REPO_ROOT / "data" / "reference"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

log = logging.getLogger("fetch_reference")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phage", default="BPs", help="phage name in phagesdb (default: BPs)")
    parser.add_argument("--accession", default="NC_010762", help="NCBI accession (default: NC_010762, BPs RefSeq)")
    parser.add_argument("--gene", default="22", help="target gene number to extract (default: 22, the tail spike)")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_REF)
    parser.add_argument("--ncbi-email", default=os.environ.get("NCBI_EMAIL"), help="contact address sent to NCBI E-utilities")
    parser.add_argument("-v", "--verbose", action="store_true")
    return parser.parse_args()


def fetch_phagesdb_genome(session, phage: str, out_dir: Path) -> tuple[Path, str]:
    """Download the genome FASTA from phagesdb. Returns (path, sequence)."""
    record = phagesdb.fetch_phage(session, phage)
    url = record.get("fasta_file")
    if not url:
        raise RuntimeError(f"phagesdb has no fasta_file for {phage}")

    log.info("phagesdb %s: %s bp, %s%% GC, cluster %s/%s",
             phage,
             record.get("genome_length"),
             record.get("gcpercent"),
             (record.get("pcluster") or {}).get("cluster"),
             (record.get("psubcluster") or {}).get("subcluster"))

    response = session.get(url, timeout=120)
    response.raise_for_status()
    dest = out_dir / f"{phage}.fasta"
    dest.write_text(response.text)

    seq = "".join(ln.strip() for ln in response.text.splitlines() if not ln.startswith(">"))
    reported = record.get("genome_length")
    if reported and len(seq) != int(reported):
        log.warning("phagesdb FASTA is %d bp but the record reports %d bp", len(seq), int(reported))
    log.info("wrote %s (%d bp)", dest, len(seq))
    return dest, seq


def fetch_genbank(session, accession: str, out_dir: Path, email: str | None) -> Path:
    """Download an annotated GenBank record from NCBI."""
    params = {
        "db": "nuccore",
        "id": accession,
        # gbwithparts guarantees the sequence is inline rather than referenced.
        "rettype": "gbwithparts",
        "retmode": "text",
        "tool": "MycoEvo",
    }
    if email:
        params["email"] = email
    else:
        log.info("no --ncbi-email given; NCBI requests but does not require one")

    response = session.get(EUTILS, params=params, timeout=180)
    response.raise_for_status()

    if "LOCUS" not in response.text[:2000]:
        raise RuntimeError(f"NCBI did not return a GenBank record for {accession}:\n{response.text[:400]}")

    dest = out_dir / f"{accession}.gb"
    dest.write_text(response.text)
    log.info("wrote %s (%d bytes)", dest, len(response.text))
    return dest


def cds_table(record) -> pd.DataFrame:
    """One row per CDS, with the qualifiers useful for identifying a gene."""
    rows = []
    for feature in record.features:
        if feature.type != "CDS":
            continue
        q = feature.qualifiers
        translation = (q.get("translation") or [""])[0]
        rows.append({
            "gene": (q.get("gene") or [""])[0],
            "locus_tag": (q.get("locus_tag") or [""])[0],
            "product": (q.get("product") or [""])[0],
            "note": (q.get("note") or [""])[0],
            # GenBank is 1-based inclusive; Biopython parses to 0-based
            # half-open. Report 1-based so the numbers match the flat file.
            "start": int(feature.location.start) + 1,
            "end": int(feature.location.end),
            "strand": "+" if feature.location.strand == 1 else "-",
            "length_bp": int(feature.location.end) - int(feature.location.start),
            "length_aa": len(translation),
            "translation": translation,
        })
    return pd.DataFrame(rows)


def find_gene(cds: pd.DataFrame, gene: str) -> pd.DataFrame:
    """Candidate rows for the requested gene number, best match first.

    Phage GenBank records are inconsistent about where the gene number lives,
    so match on gene, locus_tag and product rather than assuming one.
    """
    gene = str(gene)
    exact_gene = cds["gene"].astype(str).str.strip() == gene
    locus_suffix = cds["locus_tag"].astype(str).str.strip().str.endswith(f"_{gene}")
    product_gp = cds["product"].astype(str).str.contains(rf"\bgp{gene}\b", case=False, regex=True, na=False)

    score = exact_gene.astype(int) * 4 + locus_suffix.astype(int) * 2 + product_gp.astype(int)
    hits = cds[score > 0].copy()
    hits["match_score"] = score[score > 0]
    return hits.sort_values("match_score", ascending=False)


def main() -> int:
    args = parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(message)s",
        datefmt="%H:%M:%S",
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    session = phagesdb.make_session()

    _, pdb_seq = fetch_phagesdb_genome(session, args.phage, args.out_dir)
    gb_path = fetch_genbank(session, args.accession, args.out_dir, args.ncbi_email)

    record = SeqIO.read(gb_path, "genbank")
    gb_seq = str(record.seq).upper()
    log.info("NCBI %s: %d bp, %s", args.accession, len(gb_seq), record.description[:70])

    # Cross-check the two deposits before trusting coordinates across them.
    if len(pdb_seq) != len(gb_seq):
        log.warning("LENGTH MISMATCH: phagesdb %d bp vs NCBI %d bp", len(pdb_seq), len(gb_seq))
        log.warning("  Coordinates below are relative to the NCBI record.")
    elif pdb_seq.upper() != gb_seq:
        diffs = sum(1 for a, b in zip(pdb_seq.upper(), gb_seq) if a != b)
        log.warning("SEQUENCE MISMATCH: same length but %d differing positions", diffs)
    else:
        log.info("phagesdb and NCBI sequences are identical")

    cds = cds_table(record)
    if cds.empty:
        log.error("no CDS features in %s -- cannot extract a gene", gb_path)
        return 1

    cds_path = args.out_dir / f"{args.phage}_cds.tsv"
    cds.drop(columns=["translation"]).to_csv(cds_path, sep="\t", index=False)
    log.info("wrote %s (%d CDS)", cds_path, len(cds))

    hits = find_gene(cds, args.gene)
    if hits.empty:
        log.error("no CDS matched gene %s. Inspect %s and pass --gene explicitly.", args.gene, cds_path)
        return 1

    if len(hits) > 1:
        log.warning("%d CDS matched gene %s; using the highest-scoring one", len(hits), args.gene)
        print(hits[["gene", "locus_tag", "product", "start", "end", "match_score"]].to_string(index=False))

    hit = hits.iloc[0]
    nt = gb_seq[hit["start"] - 1 : hit["end"]]
    if hit["strand"] == "-":
        nt = str(Seq(nt).reverse_complement())

    aa = hit["translation"] or str(Seq(nt).translate(to_stop=True))
    gc = 100.0 * sum(nt.count(b) for b in "GC") / len(nt)

    tag = f"{args.phage}_gp{args.gene}"
    (args.out_dir / f"{tag}.fna").write_text(f">{tag} nt {hit['start']}..{hit['end']} strand={hit['strand']}\n{nt}\n")
    (args.out_dir / f"{tag}.faa").write_text(f">{tag} aa product={hit['product']}\n{aa}\n")

    print()
    print("=" * 68)
    print(f"TARGET GENE: {args.phage} gp{args.gene}")
    print("=" * 68)
    print(f"  product    : {hit['product'] or '(none annotated)'}")
    print(f"  locus_tag  : {hit['locus_tag'] or '(none)'}")
    print(f"  coordinates: {hit['start']}..{hit['end']} ({hit['strand']})")
    print(f"  length     : {len(nt)} bp / {len(aa)} aa")
    print(f"  GC         : {gc:.1f}%")
    print()
    print("  !! CONFIRM the product annotation actually describes a tail spike /")
    print("     minor tail protein before building anything on it. Gene numbering")
    print(f"     differs between deposits -- cross-check against {cds_path.name}.")
    print()
    print("  Paste into config/project.yaml under `template:`")
    print("  " + "-" * 44)
    print(f"    gp22_start: {hit['start']}")
    print(f"    gp22_end: {hit['end']}")
    print(f"    gp22_length_bp: {len(nt)}")
    print(f"    gp22_length_aa: {len(aa)}")
    print(f"    gp22_strand: '{hit['strand']}'")
    print()
    print("  and under `filters.tier1_sequence:` (WT +/- 10%)")
    print("  " + "-" * 44)
    print(f"    length_min_bp: {int(len(nt) * 0.9)}")
    print(f"    length_max_bp: {int(len(nt) * 1.1)}")
    print("=" * 68)
    print()
    return 0


if __name__ == "__main__":
    sys.exit(main())
