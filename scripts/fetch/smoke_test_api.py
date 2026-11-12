#!/usr/bin/env python3
"""Smoke test for the phagesdb API client. Run before trusting a big fetch.

Deliberately depends only on `requests`, not pandas or Biopython, so it runs
on the login node without the conda env built. It makes a handful of small
requests and finishes in well under 30 seconds.

Checks, in order:
  1. BPs record flattens to scalars with the expected values
  2. Subcluster rosters resolve and contain their members
  3. Pagination follows `next` correctly across page boundaries
  4. Host-genus values are names, so client-side filtering selects something
  5. Server-side filtering is still broken, justifying the client-side design

Test 1 exists because the host fields are nested objects that `or`-fallback
logic silently turned into dicts, which made every host filter match nothing.
Test 5 exists because if phagesdb ever fixes its query parameters, the
client-side-only design can be revisited.

Usage:
    python scripts/fetch/smoke_test_api.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phagesdb  # noqa: E402

SAMPLE_SIZE = 500


def main() -> int:
    logging.basicConfig(level=logging.WARNING, format="    %(message)s")
    session = phagesdb.make_session()
    failures: list[str] = []

    def check(label: str, condition: bool, detail: str = "") -> None:
        if condition:
            print(f"  PASS  {label}")
        else:
            print(f"  FAIL  {label} {detail}")
            failures.append(label)

    print("\n1. BPs record flattens to scalars")
    row = phagesdb.flatten_phage(phagesdb.fetch_phage(session, "BPs"))
    check("name/cluster/subcluster", (row["phage_name"], row["cluster"], row["subcluster"]) == ("BPs", "G", "G1"),
          f"got {(row['phage_name'], row['cluster'], row['subcluster'])}")
    check("genome length 41901", row["genome_length"] == 41901, f"got {row['genome_length']}")
    check("host genus is a name", row["host_genus"] == "Mycobacterium", f"got {row['host_genus']!r}")
    check("host species is a name", row["host_species"] == "smegmatis", f"got {row['host_species']!r}")
    check("no nested objects leaked", all(not isinstance(v, (dict, list)) for v in row.values()))
    check("has a FASTA URL", bool(row["fasta_file"]))

    print("\n2. Subcluster roster resolves")
    roster = phagesdb.fetch_roster(session, "subclusters", "G1")
    members = roster.get("phage_set") or []
    check("G1 parent is cluster G", (roster.get("parent_cluster") or {}).get("cluster") == "G")
    check("BPs is in the G1 roster", "BPs" in members)
    check("roster is non-trivial", len(members) > 10, f"got {len(members)}")

    print("\n3. Pagination across page boundaries")
    names: list[str] = []
    for record in phagesdb.iter_collection(session, "sequenced_phages", page_size=5):
        names.append(record["phage_name"])
        if len(names) == 12:
            break
    check("12 records over 3 pages, no duplicates", len(set(names)) == 12, f"got {len(set(names))} unique")

    print(f"\n4. Host genus distribution in the first {SAMPLE_SIZE} sequenced phages")
    genera: dict[str, int] = {}
    for record in phagesdb.iter_collection(session, "sequenced_phages", page_size=SAMPLE_SIZE):
        flat = phagesdb.flatten_phage(record)
        genera[flat["host_genus"]] = genera.get(flat["host_genus"], 0) + 1
        if sum(genera.values()) >= SAMPLE_SIZE:
            break
    for genus, n in sorted(genera.items(), key=lambda kv: -kv[1]):
        print(f"          {genus!s:<20} {n:>4}")
    myco = genera.get("Mycobacterium", 0)
    check("Mycobacterium filter matches rows", myco > 0)
    print(f"          -> Mycobacterium is {100 * myco / max(sum(genera.values()), 1):.0f}% of the sequenced set;"
          f" the corpus is NOT all mycobacteriophage")

    print("\n5. Server-side filtering is still broken")
    unfiltered = phagesdb.get_json(session, phagesdb.API_ROOT + "/phages/?page_size=1")["count"]
    filtered = phagesdb.get_json(session, phagesdb.API_ROOT + "/phages/?cluster=G&page_size=1")["count"]
    print(f"          unfiltered={unfiltered}  ?cluster=G={filtered}")
    check("counts identical, so filters are ignored", unfiltered == filtered,
          "-- filters may now work; revisit the client-side-only design in phagesdb.py")

    print()
    if failures:
        print(f"{len(failures)} CHECK(S) FAILED: {', '.join(failures)}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
