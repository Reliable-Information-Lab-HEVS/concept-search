#!/usr/bin/env python3
"""Split extracted documents into paragraphs; keep keyword paragraphs and their neighbors.

    python paragraphs.py data/raw/sicpa/20261210T145844Z.jsonl.gz
    -> data/processed/sicpa/20261210T145844Z/paragraphs.parquet (+ paragraphs.stats.json)

Per document:
  1. split the text into lines / blank-line blocks, merge short lines into paragraphs of at
     least MIN_CHARS, split overlong ones at sentence ends (<= MAX_CHARS, fits 512 tokens);
  2. drop junk paragraphs (too short, mostly non-letters, |-tables like patent citations);
  3. mark paragraphs that contain the keyword (case/accent-insensitive, whole word, plural ok);
  4. keep keyword paragraphs plus the paragraph before and after (role = "neighbor").
Then exact-duplicate paragraphs across documents (boilerplate, syndicated copies) are dropped,
keeping the first occurrence.

Columns: para_id, doc_id, rank, para_idx, n_paras_doc, has_keyword, role, text, n_chars,
language, datasets, url.
"""

import argparse
import gzip
import json
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path

import pandas as pd

MIN_CHARS = 200     # merge consecutive lines until a paragraph has at least this many chars
MAX_CHARS = 1500    # ~ 512 tokens for e5; longer blocks are split at sentence ends
MIN_KEEP = 40       # drop paragraphs shorter than this after merging
MIN_ALPHA = 0.5     # drop paragraphs where letters are < 50% of characters
NEIGHBORS = 1       # paragraphs kept on each side of a keyword paragraph

SENT_END = re.compile(r"(?<=[.!?。！？])\s+")


def fold(s):
    """Lowercase and strip accents, like the index's matching."""
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def keyword_regex(query):
    words = [re.escape(fold(w)) for w in re.findall(r"\w+", query)]
    # words of the query in order, separated by any non-word chars ("dual-use" = "dual use")
    core = r"\W+".join(words)
    return re.compile(rf"(?<!\w){core}(?:s|es)?(?!\w)")


def split_long(block):
    if len(block) <= MAX_CHARS:
        return [block]
    out, cur = [], ""
    for sent in SENT_END.split(block):
        while len(sent) > MAX_CHARS:  # no sentence end: hard cut at a space
            cut = sent.rfind(" ", 0, MAX_CHARS)
            cut = cut if cut > MAX_CHARS // 2 else MAX_CHARS
            if cur:
                out.append(cur)
                cur = ""
            out.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if cur and len(cur) + 1 + len(sent) > MAX_CHARS:
            out.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        out.append(cur)
    return out


def split_paragraphs(text):
    paras, cur = [], ""
    for block in re.split(r"\n\s*\n", text):
        for line in block.split("\n"):
            line = " ".join(line.split())
            if not line:
                continue
            cur = f"{cur}\n{line}" if cur else line
            if len(cur) >= MIN_CHARS:
                paras.extend(split_long(cur))
                cur = ""
        # a blank line ends a paragraph only if it is long enough; else keep merging
    if cur:
        if paras and len(cur) < MIN_CHARS and len(paras[-1]) + len(cur) <= MAX_CHARS:
            paras[-1] = f"{paras[-1]}\n{cur}"
        else:
            paras.extend(split_long(cur))
    return paras


def is_junk(p):
    if len(p) < MIN_KEEP:
        return True
    letters = sum(c.isalpha() for c in p)
    if letters / len(p) < MIN_ALPHA:
        return True
    # tables, e.g. patent citation lists "|US2012...||Aug 20, 2010||Mimaki ...|"
    return p.count("|") >= 4 and p.count("|") / len(p) > 0.02


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("input", nargs="+",
                    help="data/raw/<slug>/<run_id>.jsonl.gz; the first is the main keyword, further files "
                         "are samples for its variants (merged, deduplicated by document id)")
    ap.add_argument("--out-dir", default=str(Path(__file__).resolve().parent.parent / "data/processed"))
    ap.add_argument("--out", help="exact output directory (default: <out-dir>/<slug>/<run_id> of the first input)")
    ap.add_argument("--neighbors", type=int, default=NEIGHBORS)
    a = ap.parse_args()

    inp = Path(a.input[0])
    run_id = inp.name.removesuffix(".jsonl.gz")
    slug = inp.parent.name
    out = Path(a.out) if a.out else Path(a.out_dir) / slug / run_id
    out.mkdir(parents=True, exist_ok=True)

    docs, seen, queries = [], set(), []
    for f in a.input:
        for line in gzip.open(f, "rt", encoding="utf-8"):
            d = json.loads(line)
            if d["query"] not in queries:
                queries.append(d["query"])
            if d["id"] not in seen:
                seen.add(d["id"])
                docs.append(d)
    query, variants = queries[0], queries[1:]
    kw = re.compile("|".join(keyword_regex(q).pattern for q in queries))

    rows, n_split, n_junk, docs_without_kw = [], 0, 0, 0
    for d in docs:
        paras = [p for p in split_paragraphs(d["text"])]
        n_split += len(paras)
        good = [p for p in paras if not is_junk(p)]
        n_junk += len(paras) - len(good)
        hits = [bool(kw.search(fold(p))) for p in good]
        if not any(hits):
            docs_without_kw += 1
            continue
        keep = set()
        for i, h in enumerate(hits):
            if h:
                keep.update(range(max(0, i - a.neighbors), min(len(good), i + a.neighbors + 1)))
        for i in sorted(keep):
            rows.append({
                "doc_id": d["id"], "rank": d["rank"], "para_idx": i, "n_paras_doc": len(good),
                "has_keyword": hits[i], "role": "keyword" if hits[i] else "neighbor",
                "text": good[i], "n_chars": len(good[i]),
                "language": ",".join(d["language"]), "datasets": ",".join(d["datasets"]),
                "url": d["urls"][0] if d["urls"] else "",
                "source_query": d["query"],
            })

    df = pd.DataFrame(rows)
    n_before = len(df)
    df["_norm"] = df["text"].map(lambda t: " ".join(fold(t).split()))
    df = df.drop_duplicates("_norm").drop(columns="_norm").reset_index(drop=True)
    df.insert(0, "para_id", [f"{r.doc_id[:16]}_{r.para_idx}" for r in df.itertuples()])
    df.to_parquet(out / "paragraphs.parquet", index=False)

    stats = {
        "input": [str(f) for f in a.input], "query": query, "variants": variants,
        "keyword_regex": kw.pattern, "docs": len(docs),
        "docs_per_query": dict(Counter(d["query"] for d in docs)),
        "docs_without_keyword_in_text": docs_without_kw,
        "paragraphs_split": n_split, "paragraphs_junk": n_junk,
        "paragraphs_selected": n_before, "duplicates_dropped": n_before - len(df),
        "paragraphs_saved": len(df), "role_counts": df["role"].value_counts().to_dict(),
        "median_chars": statistics.median(df["n_chars"]) if len(df) else 0,
        "max_chars": int(df["n_chars"].max()) if len(df) else 0,
        "languages": dict(Counter(df["language"]).most_common(10)),
        "params": dict(MIN_CHARS=MIN_CHARS, MAX_CHARS=MAX_CHARS, MIN_KEEP=MIN_KEEP,
                       MIN_ALPHA=MIN_ALPHA, neighbors=a.neighbors),
    }
    (out / "paragraphs.stats.json").write_text(json.dumps(stats, indent=2, ensure_ascii=False))
    print(json.dumps(stats, indent=2, ensure_ascii=False))
    print(f"-> {out / 'paragraphs.parquet'}")


if __name__ == "__main__":
    main()
