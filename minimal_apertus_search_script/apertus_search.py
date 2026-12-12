#!/usr/bin/env python3
"""Minimal client for the Apertus Data Search API. Standard library only.

    export APERTUS_SEARCH_API_KEY=aps_...
    python apertus_search.py "one-china principle"
    python apertus_search.py "swiss alps" --size 20 --languages de
    python apertus_search.py "gradient descent" --datasets wikipedia fineweb-edu
    python apertus_search.py "climate policy" --date-from 2020-01-01 --json > hits.json

    # exact phrase, allowing one word in between ("prompt injection" or "prompt-based injection")
    python apertus_search.py "prompt injection" --mode phrase --slop 1
    # boolean phrases: must contain "large language model", plus "jailbreak" or "red teaming",
    # but not "video game"
    python apertus_search.py --must "large language model" --should jailbreak \\
        --should "red teaming" --must-not "video game"
    # exact number of matches, no ranking and no 10,000 cap
    python apertus_search.py "data poisoning" --languages en --count
"""

import argparse
import html
import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

BASE_URL = "https://apertus-search-api.swissai.svc.cscs.ch"
# Phrase queries, boolean phrases and exact counts can take several minutes on 4.85B
# documents; the server gives up just under 300s.
TIMEOUT = 300


def api_get(path, params=None):
    key = os.environ.get("APERTUS_SEARCH_API_KEY")
    if not key:
        sys.exit("Set APERTUS_SEARCH_API_KEY to your aps_... key first.")
    # doseq=True turns a list into repeated parameters: languages=en&languages=de
    url = f"{BASE_URL}{path}?{urllib.parse.urlencode(params or {}, doseq=True)}"
    req = urllib.request.Request(url, headers={"X-API-Key": key})
    try:
        with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
            return json.load(resp)
    except urllib.error.HTTPError as e:
        sys.exit(f"HTTP {e.code}: {e.read().decode(errors='replace')}")


def _query_params(q="", mode="all", slop=0, must=(), should=(), must_not=(),
                  languages=(), datasets=(), date_from=None, date_to=None,
                  exact_languages=False, include_no_lang=False, include_no_date=False):
    """Parameters shared by /api/search and /api/count."""
    params = {"q": q, "mode": mode, "slop": slop,
              "must": list(must), "should": list(should), "must_not": list(must_not),
              "languages": list(languages), "datasets": list(datasets)}
    if date_from:
        params["date_from"] = date_from
    if date_to:
        params["date_to"] = date_to
    for flag, on in [("exact_languages", exact_languages), ("include_no_lang", include_no_lang),
                     ("include_no_date", include_no_date)]:
        if on:
            params[flag] = "true"
    return params


def search(q="", size=10, page=0, exact_total=False, **query):
    """Ranked hits. `query` takes the keyword arguments of _query_params."""
    params = {**_query_params(q, **query), "size": size, "page": page}
    if exact_total:
        params["exact_total"] = "true"
    return api_get("/api/search", params)


def count(q="", **query):
    """Exact number of matching documents."""
    return api_get("/api/count", _query_params(q, **query))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("query", nargs="?", default="",
                   help="search text; may be omitted when --must/--should is given")
    p.add_argument("--mode", choices=["all", "any", "phrase"], default="all",
                   help="all: every word, any order (default); any: at least one word; "
                        "phrase: the words in this order")
    p.add_argument("--slop", type=int, default=0,
                   help="for phrases: how many word moves are allowed (0 = exact sequence)")
    p.add_argument("--must", action="append", default=[], metavar="PHRASE",
                   help="phrase that must occur; repeatable")
    p.add_argument("--should", action="append", default=[], metavar="PHRASE",
                   help="at least one of these phrases must occur; repeatable")
    p.add_argument("--must-not", action="append", default=[], metavar="PHRASE",
                   help="phrase that must not occur; repeatable")
    p.add_argument("--languages", nargs="*", default=[],
                   help="e.g. en de zh; de also matches deu/ger, zh all Chinese languages; "
                        "see README")
    p.add_argument("--exact-languages", action="store_true",
                   help="filter on exactly the given codes, without expansion")
    p.add_argument("--datasets", nargs="*", default=[], help="e.g. wikipedia fineweb-edu")
    p.add_argument("--date-from", help="YYYY-MM-DD")
    p.add_argument("--date-to", help="YYYY-MM-DD")
    p.add_argument("--include-no-lang", action="store_true",
                   help="with --languages, also keep documents without a language tag")
    p.add_argument("--include-no-date", action="store_true",
                   help="with a date range, also keep documents without a date")
    p.add_argument("--size", type=int, default=10, help="hits per page, 1-100")
    p.add_argument("--page", type=int, default=0)
    p.add_argument("--exact-total", action="store_true",
                   help="count all matches instead of stopping at 10,000 (slower)")
    p.add_argument("--count", action="store_true",
                   help="only print the exact number of matches (/api/count)")
    p.add_argument("--json", action="store_true", help="print the raw JSON response")
    a = p.parse_args()
    # Documents are multilingual; a Windows console's default code page cannot print them all.
    sys.stdout.reconfigure(encoding="utf-8")

    query = dict(mode=a.mode, slop=a.slop, must=a.must, should=a.should, must_not=a.must_not,
                 languages=a.languages, datasets=a.datasets, date_from=a.date_from,
                 date_to=a.date_to, exact_languages=a.exact_languages,
                 include_no_lang=a.include_no_lang, include_no_date=a.include_no_date)

    if a.count:
        res = count(a.query, **query)
        print(json.dumps(res, indent=2) if a.json else f"{res['count']} matching documents")
        return

    res = search(a.query, a.size, a.page, a.exact_total, **query)
    if a.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    total = f"{res['total']}+" if res.get("total_relation") == "gte" else res["total"]
    print(f"{total} matching documents, showing page {res['page']}\n")
    for i, hit in enumerate(res["hits"], 1 + res["page"] * res["size"]):
        url = next((s.get("url") for s in hit["sources"] if s.get("url")), "")
        print(f"{i}. [{', '.join(hit['datasets'])} | {', '.join(hit['language'])}] "
              f"score {hit['score']:.1f}  {url}")
        # The snippet is HTML with <mark> around matched terms, and the server drops the
        # whitespace next to those tags; render it as readable plain text.
        snippet = " ".join(html.unescape(re.sub(r"</?mark>", " ", hit["snippet"])).split())
        print(f"   {snippet[:300]}\n")


if __name__ == "__main__":
    main()
