#!/usr/bin/env python3
"""Extract documents containing a seed keyword from the Apertus pretraining-data index.

    export APERTUS_SEARCH_API_KEY=aps_...
    python extract.py --query "SICPA" --n-docs 50          # code datasets excluded by default
    python extract.py --query "drone" --n-docs 1000 --languages en --languages de
    python extract.py --query "drone" --n-docs 1000 --run-id 20261210T150000Z   # resume

Sampling: hits are not taken from the top only. Pages are spread evenly over the reachable
rank range min(total, 10000); every hit keeps its rank. Documents are deduplicated by id.

Output in <out-dir>/<query_slug>/:
    <run_id>.jsonl.gz       one document per line
    <run_id>.manifest.json  parameters, count, sampled ranks, failures
    <run_id>.log            run log
Re-running with the same --run-id resumes: pages already saved are skipped.
"""

import argparse
import datetime as dt
import gzip
import json
import logging
import math
import os
import re
import socket
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

from apertus_search import BASE_URL, TIMEOUT, _query_params  # client in this folder

DATA = Path(__file__).resolve().parent.parent / "data"

MAX_RANK = 10_000      # only the first 10,000 ranks are reachable
MAX_SIZE = 100         # max hits per request
PAUSE_S = 1.0          # pause between requests (no parallel requests)
MAX_RETRIES = 3
SMALL_N_POSITIONS = 10  # for --n-docs < 1000: spread over this many positions

# All datasets in the index (from /api/aggregations, 2026-12-10). The API can only *include*
# datasets, so exclusion = include every other one.
ALL_DATASETS = [
    "fineweb-1", "fineweb-edu", "fineweb-2", "dclm", "starcoder", "paradocs", "europarl",
    "wikipedia", "stackv2-edu", "megamath-web", "starcoder-extras", "finemath", "infiwebmath",
    "sft-mixture", "flan", "alignment", "euroblocks", "institutional-books", "canaries",
    "gutenberg",
]
CODE_DATASETS = ["starcoder", "starcoder-extras", "stackv2-edu"]

log = logging.getLogger("extract")


class ApiError(Exception):
    pass


def api_get(path, params):
    """GET with retries on timeouts / connection errors / 5xx. The key goes only in a header."""
    key = os.environ.get("APERTUS_SEARCH_API_KEY")
    if not key:
        sys.exit("Set APERTUS_SEARCH_API_KEY first.")
    url = f"{BASE_URL}{path}?{urllib.parse.urlencode(params, doseq=True)}"
    req = urllib.request.Request(url, headers={"X-API-Key": key})
    for attempt in range(MAX_RETRIES + 1):
        try:
            t0 = time.monotonic()
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                data = json.load(resp)
            log.debug("%s %.1fs", path, time.monotonic() - t0)
            return data
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:300]
            if e.code < 500:
                raise ApiError(f"HTTP {e.code}: {body}") from None
            err = f"HTTP {e.code}: {body}"
        except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError) as e:
            err = f"{type(e).__name__}: {e}"
        if attempt == MAX_RETRIES:
            raise ApiError(f"giving up after {MAX_RETRIES} retries: {err}")
        wait = 5 * 2 ** attempt
        log.warning("%s failed (%s); retry %d/%d in %ds", path, err, attempt + 1, MAX_RETRIES, wait)
        time.sleep(wait)


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-") or "empty"


def plan_pages(n_docs, reachable):
    """Page size and an ordered list of page numbers to fetch.

    Pages are evenly spread over [0, reachable). The first ceil(n_docs/size) pages are the
    main sample; further pages (in-between positions) are only used if deduplication or
    failures leave us short.
    """
    if n_docs >= SMALL_N_POSITIONS * MAX_SIZE:
        size = MAX_SIZE
    else:  # small runs: several smaller pages instead of one big one
        size = max(1, math.ceil(n_docs / SMALL_N_POSITIONS))
    size = min(size, reachable) or 1
    # at the 10,000 cap only full pages are allowed ((page+1)*size <= 10000); below it the
    # last page may be partial
    n_pages_total = reachable // size if reachable >= MAX_RANK else math.ceil(reachable / size)
    n_main = min(math.ceil(n_docs / size), n_pages_total)

    order, seen = [], set()
    k = n_main
    while len(order) < n_pages_total:
        for i in range(k):
            p = (i * n_pages_total) // k
            if p not in seen:
                seen.add(p)
                order.append(p)
        if k >= n_pages_total:
            break
        k = min(2 * k, n_pages_total)
    return size, order, n_main


def doc_record(query, hit, rank):
    return {
        "query": query,
        "id": hit["id"],
        "rank": rank,
        "score": hit.get("score"),
        "datasets": hit.get("datasets", []),
        "language": hit.get("language", []),
        "date": hit.get("date", []),
        "urls": [s["url"] for s in hit.get("sources", []) if s.get("url")],
        "text": hit.get("text", ""),
        "snippet": hit.get("snippet", ""),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--query", required=True)
    p.add_argument("--n-docs", type=int, required=True)
    p.add_argument("--languages", action="append", default=[],
                   help="language filter; repeatable (--languages en --languages de)")
    p.add_argument("--mode", choices=["all", "any", "phrase"], default="all")
    p.add_argument("--out-dir", default=str(DATA / "raw"))
    p.add_argument("--exclude-datasets", action="append", default=None, metavar="DATASET",
                   help="dataset to exclude; repeatable (default: code datasets "
                        + ", ".join(CODE_DATASETS) + ")")
    p.add_argument("--include-code", action="store_true",
                   help="search all datasets, including code")
    p.add_argument("--run-id", help="resume / name a run (default: UTC timestamp)")
    a = p.parse_args()

    out = Path(a.out_dir) / slugify(a.query)
    out.mkdir(parents=True, exist_ok=True)
    run_id = a.run_id or dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    data_path = out / f"{run_id}.jsonl.gz"
    manifest_path = out / f"{run_id}.manifest.json"

    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(sys.stderr),
                  logging.FileHandler(out / f"{run_id}.log", encoding="utf-8")])

    excluded = [] if a.include_code else sorted(set(a.exclude_datasets or CODE_DATASETS))
    unknown = set(excluded) - set(ALL_DATASETS)
    if unknown:
        sys.exit(f"unknown dataset(s): {sorted(unknown)}")
    included = [d for d in ALL_DATASETS if d not in excluded] if excluded else []
    params = dict(query=a.query, n_docs=a.n_docs, languages=a.languages, mode=a.mode,
                  exclude_datasets=excluded)
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    if manifest:
        if manifest["params"] != params:
            sys.exit(f"run {run_id} exists with different parameters: {manifest['params']}")
        log.info("resuming run %s (%d pages done)", run_id, len(manifest["pages_done"]))
    else:
        manifest = {"run_id": run_id, "params": params,
                    "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                    "status": "in_progress", "pages_done": [], "failures": []}

    qp = _query_params(a.query, mode=a.mode, languages=a.languages, datasets=included)

    def save_manifest():
        tmp = manifest_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(manifest, indent=2, ensure_ascii=False))
        tmp.replace(manifest_path)

    # 1. exact count
    if "count" not in manifest:
        res = api_get("/api/count", qp)
        manifest["count"] = res["count"]
        manifest["count_languages"] = res.get("languages", [])
        save_manifest()
        time.sleep(PAUSE_S)
    total = manifest["count"]
    log.info("query=%r mode=%s languages=%s excluded datasets=%s: %d matching documents "
             "(exact count)", a.query, a.mode, a.languages or "all", excluded or "none", total)

    reachable = min(total, MAX_RANK)
    if reachable == 0:
        manifest.update(status="done", docs_saved=0, sampled_ranks=[])
        save_manifest()
        log.info("nothing to extract")
        return
    size, order, n_main = plan_pages(a.n_docs, reachable)
    manifest.update(reachable_ranks=reachable, page_size=size, planned_pages=order[:n_main])
    log.info("reachable ranks 1..%d; page size %d; %d main sample positions",
             reachable, size, n_main)

    # resume state: ids already in the file
    seen_ids, ranks = set(), []
    if data_path.exists():
        with gzip.open(data_path, "rt", encoding="utf-8") as f:
            for line in f:
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    break  # truncated tail from an interrupted write
                seen_ids.add(d["id"])
                ranks.append(d["rank"])
    done_pages = set(manifest["pages_done"])
    n_dropped = manifest.get("dropped_excluded_dataset", 0)

    for page in order:
        if len(seen_ids) >= a.n_docs:
            break
        if page in done_pages:
            continue
        first_rank = page * size + 1
        try:
            res = search_page(qp, size, page)
        except ApiError as e:
            log.error("page %d (ranks %d-%d) failed: %s", page, first_rank, first_rank + size - 1, e)
            manifest["failures"].append({"page": page, "first_rank": first_rank, "error": str(e)})
            save_manifest()
            time.sleep(PAUSE_S)
            continue
        new = []
        for i, hit in enumerate(res["hits"]):
            if hit["id"] in seen_ids or len(seen_ids) >= a.n_docs:
                continue
            if set(hit.get("datasets", [])) & set(excluded):
                n_dropped += 1  # also present in an excluded dataset
                continue
            seen_ids.add(hit["id"])
            new.append(doc_record(a.query, hit, first_rank + i))
        if new:
            with gzip.open(data_path, "at", encoding="utf-8") as f:
                for d in new:
                    f.write(json.dumps(d, ensure_ascii=False) + "\n")
        ranks.extend(d["rank"] for d in new)
        manifest["pages_done"].append(page)
        manifest["dropped_excluded_dataset"] = n_dropped
        manifest["failures"] = [f for f in manifest["failures"] if f["page"] != page]
        save_manifest()
        log.info("page %d (ranks %d-%d): %d hits, %d new -> %d/%d docs",
                 page, first_rank, first_rank + size - 1, len(res["hits"]), len(new),
                 len(seen_ids), a.n_docs)
        time.sleep(PAUSE_S)

    # all matches fetched (fewer than n_docs exist): duplicates / excluded datasets can leave a few short
    exhausted = (reachable <= a.n_docs and not manifest["failures"]
                 and set(manifest.get("planned_pages", [])) <= set(manifest["pages_done"]))
    manifest.update(
        status="done" if len(seen_ids) >= min(a.n_docs, reachable) or exhausted else "incomplete",
        finished_utc=dt.datetime.now(dt.timezone.utc).isoformat(),
        docs_saved=len(seen_ids),
        sampled_ranks=sorted(ranks),
        output=data_path.name)
    save_manifest()
    log.info("run %s %s: %d docs saved to %s", run_id, manifest["status"], len(seen_ids), data_path)
    if manifest["failures"]:
        log.warning("%d page(s) failed; see manifest", len(manifest["failures"]))


def search_page(qp, size, page):
    return api_get("/api/search", {**qp, "size": size, "page": page})


if __name__ == "__main__":
    main()
