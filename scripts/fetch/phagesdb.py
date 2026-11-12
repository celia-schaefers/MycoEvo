"""Minimal client for the phagesdb.org API (Actinobacteriophage Database).

READ THIS BEFORE ADDING A QUERY PARAMETER
-----------------------------------------
The phagesdb API silently ignores query parameters it does not recognize and
returns the FULL unfiltered collection instead of an error. Verified against
the live API on 2026-11-05:

    /api/phages/?subcluster=G1    -> count = 32417
    /api/phages/?cluster=G        -> count = 32417
    /api/phages/?seq_finished=True-> count = 32417
    /api/phages/                  -> count = 32417   (identical)
    /api/genes/?phage_name=BPs    -> returned 20ES genes, count = 598050

So a script that "filters" server-side gets everything and never knows. Every
filter in this project is applied client-side, in Python, on data we actually
inspected.

Cluster and subcluster membership comes from the dedicated roster endpoints,
which DO work:

    /api/clusters/G/      -> {"subclusters_set": [...], "phage_set": [names]}
    /api/subclusters/G1/  -> {"parent_cluster": {...}, "phage_set": [names]}

Note that a roster's `phage_set` includes phages that were isolated but never
sequenced, so it must be intersected with the sequenced collection.

Useful collections:
    /api/phages/            32417 records (every phage, mostly unsequenced)
    /api/sequenced_phages/   6059 records (sequencing finished) <- use this one
"""

from __future__ import annotations

import logging
import time
from typing import Any, Iterator

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

API_ROOT = "https://phagesdb.org/api"

# Generic client name. Do not put a personal email address in the User-Agent.
USER_AGENT = "MycoEvo-research-script/0.1 (academic phage genomics; contact via W&M Saha Lab)"

# phagesdb is a small academic server. page_size=5000 is accepted, but 2000
# keeps individual responses reasonable and the whole sequenced collection
# still takes only four requests.
PAGE_SIZE = 2000

# Politeness delay between requests, seconds.
REQUEST_DELAY_S = 0.34

log = logging.getLogger(__name__)


def make_session() -> requests.Session:
    """Session with retry/backoff on transient failures and server errors."""
    session = requests.Session()
    retry = Retry(
        total=5,
        connect=5,
        read=5,
        backoff_factor=1.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=frozenset(["GET"]),
        raise_on_status=False,
    )
    adapter = HTTPAdapter(max_retries=retry, pool_maxsize=4)
    session.mount("https://", adapter)
    session.mount("http://", adapter)
    session.headers.update({"User-Agent": USER_AGENT, "Accept": "application/json"})
    return session


def get_json(session: requests.Session, url: str, timeout: int = 60) -> Any:
    """GET a URL and parse JSON, raising on HTTP error."""
    log.debug("GET %s", url)
    response = session.get(url, timeout=timeout)
    response.raise_for_status()
    time.sleep(REQUEST_DELAY_S)
    return response.json()


def iter_collection(
    session: requests.Session,
    collection: str = "sequenced_phages",
    page_size: int = PAGE_SIZE,
) -> Iterator[dict]:
    """Yield every record from a paginated collection endpoint.

    Follows the `next` link rather than incrementing a page counter, so it
    stays correct if the server changes its pagination scheme.
    """
    url = f"{API_ROOT}/{collection}/?page_size={page_size}"
    seen = 0
    total: int | None = None

    while url:
        payload = get_json(session, url)
        if total is None:
            total = payload.get("count")
            log.info("%s: %s records to fetch", collection, total)

        results = payload.get("results") or []
        for record in results:
            seen += 1
            yield record

        url = payload.get("next")
        log.info("  fetched %s/%s", seen, total)

    if total is not None and seen != total:
        # Not fatal — the collection can change mid-pull — but it should be
        # visible in the log, because a silent shortfall corrupts the corpus.
        log.warning("expected %s records but received %s", total, seen)


def fetch_roster(session: requests.Session, kind: str, name: str) -> dict:
    """Fetch a cluster or subcluster roster.

    kind: "clusters" or "subclusters"
    Returns the raw record; `phage_set` holds the member names (sequenced and
    unsequenced alike).
    """
    if kind not in ("clusters", "subclusters"):
        raise ValueError(f"kind must be 'clusters' or 'subclusters', got {kind!r}")
    return get_json(session, f"{API_ROOT}/{kind}/{name}/")


def fetch_phage(session: requests.Session, name: str) -> dict:
    """Fetch a single phage record by name, e.g. 'BPs'."""
    return get_json(session, f"{API_ROOT}/phages/{name}/")


def _scalar(value: Any, *keys: str) -> Any:
    """Coerce a phagesdb field that may be either a string or a nested object.

    Several host fields are documented as names but are returned as objects:
    `host_genus` comes back as {"genus_name": "Mycobacterium", ...} and
    `host_species` as {"species_name": "smegmatis", ...}. Writing those
    straight to a table yields dicts in string columns, and every later
    equality filter against them silently matches nothing. Returns the first
    populated key when given an object, the value unchanged otherwise.
    """
    if isinstance(value, dict):
        for key in keys:
            if value.get(key):
                return value[key]
        return None
    return value


def flatten_phage(record: dict) -> dict:
    """Flatten a nested phage record into one row of scalars.

    Only the fields this project actually uses. `pcluster`/`psubcluster` and
    the host fields are nested objects in the API and may be null for phages
    that have not been clustered yet.
    """
    cluster = record.get("pcluster") or {}
    subcluster = record.get("psubcluster") or {}
    host = record.get("isolation_host") or {}

    return {
        "phage_name": record.get("phage_name"),
        "cluster": cluster.get("cluster"),
        "subcluster": subcluster.get("subcluster"),
        "temperate": cluster.get("temperate"),
        # Both of these arrive as nested objects, not names -- see _scalar.
        # isolation_host is the fallback and does hold plain strings.
        "host_genus": _scalar(record.get("host_genus"), "genus_name", "genus") or host.get("genus"),
        "host_species": _scalar(record.get("host_species"), "species_name", "species") or host.get("species"),
        "host_strain": _scalar(host.get("strain_name"), "strain_name"),
        "genome_length": record.get("genome_length"),
        "gcpercent": record.get("gcpercent"),
        "seq_finished": record.get("seq_finished"),
        "is_annotated": record.get("is_annotated"),
        "num_ORFs": record.get("num_ORFs"),
        "num_tRNAs": record.get("num_tRNAs"),
        "morphotype": record.get("morphotype"),
        "end_type": record.get("end_type"),
        "genbank_accession": record.get("genbank_accession"),
        "refseq_accession": record.get("refseq_accession"),
        "in_genbank": record.get("in_genbank"),
        "fasta_file": record.get("fasta_file"),
        "found_country": record.get("found_country"),
        "found_year": record.get("found_year"),
        "date_modified": record.get("date_modified"),
    }
