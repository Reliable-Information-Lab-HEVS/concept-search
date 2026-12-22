#!/usr/bin/env python3
"""Run the whole concept-search pipeline for a list of keywords, unattended, and write a results table.

    cd code
    nohup python batch.py ../data/concept_search_keywords.csv > ../results/logs/batch_$(date +%Y%m%dT%H%M%S).log 2>&1 &

Keyword list (default data/concept_search_keywords.csv): either a .csv with a "keyword" column (optional "rank";
optional "variants_de_fr": known variants separated by "; ", 200 extra documents are extracted per variant and
merged with the keyword's sample; multi-word / hyphenated keywords run in phrase mode), or a .txt with one keyword
per line, optionally "|phrase"; lines starting with # are ignored. --limit N runs only the first N keywords.

Phase 1 extracts all keywords first (the only step that needs the index / VPN; sequential API calls).
Phase 2 runs, per keyword: paragraphs -> embeddings -> clusters -> LLM labels -> 5-15 expansion terms.

Crash-safe: every stage writes to disk and is skipped when its output exists; extraction and labeling resume
mid-way. After a crash, sleep or reboot just run the same command again.

Data: data/raw/<slug>/ (extracted documents), data/processed/<slug>/<run>/ (paragraphs ... labels); logs in results/logs/.
Outputs (results/):
    summary.csv / summary.md      one row per keyword (docs, paragraphs, languages, clusters, terms, time)
    clusters/<slug>.csv           all labeled clusters of a keyword: LLM label, noise flag, search terms
    terms/<slug>.csv              the selected expansion terms with their source cluster and language
    timing.csv                    seconds per keyword and stage (appended on every run)
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd

CODE = Path(__file__).resolve().parent  # the pipeline scripts
ROOT = CODE.parent                      # project root: data/, results/
PY = os.environ.get("PY", sys.executable)  # python of the environment that runs batch.py
SERVER = os.environ.get("LLM_SERVER", "http://127.0.0.1:8081")  # any OpenAI-compatible server (vLLM, llama.cpp)
MAX_LABEL_CLUSTERS = 30  # label.py: largest N clusters + all other-language clusters
LLAMA = Path(os.environ.get("LLAMA_SERVER", Path.home() / "opt/llama.cpp/llama-b13171/llama-server"))
MODEL = Path(os.environ.get("LLM_MODEL_FILE", Path.home() / "models/Qwen3-4B-Q4_K_M.gguf"))
MIN_TERMS, MAX_TERMS = 5, 15
N_VARIANT_DOCS = 200  # extra sample per user-given variant (variants_de_fr column), merged with the main sample
RES = ROOT / "results"


def log(msg):
    print(f"{time.strftime('%F %T')} {msg}", flush=True)


def slugify(s):
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")


def run(cmd, env=None):
    """Run a stage; return seconds. Raises on failure (caught per keyword)."""
    t0 = time.time()
    subprocess.run(cmd, check=True, cwd=CODE, env={**os.environ, "PYTHONWARNINGS": "ignore",
                                                  "TOKENIZERS_PARALLELISM": "false", **(env or {})})
    return round(time.time() - t0, 1)


def record_time(keyword, stage, seconds, status):
    f = RES / "timing.csv"
    pd.DataFrame([{"time": time.strftime("%F %T"), "keyword": keyword, "stage": stage,
                   "seconds": seconds, "status": status}]).to_csv(
        f, mode="a", header=not f.exists(), index=False)


def server_up():
    try:
        with urllib.request.urlopen(f"{SERVER}/health", timeout=5) as r:
            return r.status == 200
    except OSError:
        return False


def ensure_server():
    if server_up():
        return
    log("starting llama-server (Qwen3-4B)")
    (ROOT / "results/logs").mkdir(parents=True, exist_ok=True)
    subprocess.Popen([str(LLAMA), "-m", str(MODEL), "--jinja", "-c", "8192", "--cache-ram", "1024", "--port", "8081",
                      "--host", "127.0.0.1"],
                     stdout=open(ROOT / "results/logs/llama-server.log", "a"),
                     stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    for _ in range(90):
        if server_up():
            return
        time.sleep(2)
    raise RuntimeError("llama-server did not start (see results/logs/llama-server.log)")


def norm_lang(code):
    return {"eng": "en", "deu": "de", "fra": "fr", "ita": "it", "spa": "es", "por": "pt", "rus": "ru",
            "tur": "tr", "ind": "id", "nld": "nl", "pol": "pl"}.get(code, code)


def select_terms(clusters, base_lang):
    """5-15 terms: non-noise clusters by size; 1 term per cluster per round; every cluster in another
    language than the keyword's main language contributes at least one term (foreign terms are wanted)."""
    ok = clusters[~clusters["is_noise"].fillna(False).astype(bool)].copy()
    ok = ok.sort_values("n_paragraphs", ascending=False)
    pools = [(r, [t for t in str(r.search_terms).split("; ") if t and t != "nan"])
             for r in ok.itertuples()]
    picked, seen = [], set()

    def take(r, t, why):
        if t.lower() not in seen:
            seen.add(t.lower())
            picked.append({"term": t, "cluster": r.topic, "cluster_label": r.label,
                           "cluster_paragraphs": r.n_paragraphs, "cluster_language": r.main_language,
                           "why": why})

    for r, terms in pools:  # foreign-language clusters first get one term each
        if norm_lang(r.main_language) != base_lang and terms:
            take(r, terms[0], "foreign-language cluster")
    rnd = 0
    while len(picked) < MAX_TERMS and any(len(t) > rnd for _, t in pools):
        for r, terms in pools:
            if len(picked) >= MAX_TERMS:
                break
            if len(terms) > rnd:
                take(r, terms[rnd], f"rank {rnd + 1} in cluster")
        rnd += 1
        if rnd >= 2 and len(picked) >= MIN_TERMS:  # at most 2 rounds unless still below the minimum
            break
    return pd.DataFrame(picked)


def variants_found(variants, lab):
    """Which known variants appear in any cluster's search terms, label or top words (case-insensitive)."""
    hay = " | ".join(lab[c].fillna("").astype(str).str.lower().str.cat(sep=" | ")
                     for c in ["search_terms", "label", "top_words"])
    return [v for v in variants if v.lower() in hay]


def summarize(keyword, mode, raw_manifest, d, label_csv, seconds_total, variants=(), rank=None):
    m = json.loads(raw_manifest.read_text())
    paras = pd.read_parquet(d / "paragraphs.parquet")
    cm = json.loads((d / "cluster.meta.json").read_text())
    lab = pd.read_csv(label_csv)
    topics = pd.read_csv(d / "topics.csv")
    lab = lab.merge(topics[["topic", "languages"]], on="topic", how="left")
    lab["main_language"] = lab["languages"].fillna("?").str.split(":").str[0].map(norm_lang)
    base_lang = norm_lang(paras["language"].str.split(",").str[0].value_counts().index[0])
    slug = slugify(keyword)
    cols = ["topic", "n_paragraphs", "n_docs", "share_neighbor", "main_language", "languages", "is_noise",
            "confidence", "label", "description", "search_terms", "top_words"]
    lab.sort_values("n_paragraphs", ascending=False)[cols].to_csv(RES / "clusters" / f"{slug}.csv", index=False)
    terms = select_terms(lab, base_lang)
    terms.to_csv(RES / "terms" / f"{slug}.csv", index=False)
    langs = paras["language"].str.split(",").str[0].map(norm_lang).value_counts(normalize=True)
    n_noise = int(lab["is_noise"].fillna(False).astype(bool).sum())
    foreign = terms[terms["cluster_language"] != base_lang] if len(terms) else terms
    return {
        "rank": rank, "keyword": keyword, "mode": mode, "matches_in_index": m["count"], "docs_extracted": m["docs_saved"],
        "docs_with_keyword_paragraphs": paras["doc_id"].nunique(), "paragraphs": len(paras),
        "share_neighbor": round((paras["role"] == "neighbor").mean(), 3),
        "languages": ", ".join(f"{k} {v:.0%}" for k, v in langs.head(5).items()),
        "clusters": cm["n_topics"], "labeled_clusters": len(lab),
        "meaningful_clusters": len(lab) - n_noise, "noise_clusters": n_noise,
        "unclustered_share": cm["outlier_share"],
        "expansion_terms": "; ".join(terms["term"]) if len(terms) else "",
        "foreign_terms": "; ".join(f"{t} ({l})" for t, l in zip(foreign["term"], foreign["cluster_language"]))
        if len(foreign) else "",
        "cluster_labels": "; ".join(lab[~lab["is_noise"].fillna(False).astype(bool)]
                                    .sort_values("n_paragraphs", ascending=False)["label"].head(15)),
        "variants_sampled": "; ".join(variants),
        "docs_per_query": "; ".join(f"{k}: {v}" for k, v in json.loads(
            (d / "paragraphs.stats.json").read_text()).get("docs_per_query", {}).items()),
        "minutes_total": round(seconds_total / 60, 1),
    }


def write_summary(rows):
    """Merge this run's rows into results/summary.csv/.md (called after every keyword)."""
    if not rows:
        return
    f = RES / "summary.csv"
    old = pd.read_csv(f) if f.exists() else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(old):
        old = old[~old["keyword"].isin(new["keyword"])]
    summ = pd.concat([old, new], ignore_index=True)
    if "rank" in summ:  # keep the order of the keyword list
        summ = summ.sort_values("rank", kind="stable")
        summ["rank"] = summ["rank"].astype("Int64")
    try:
        summ.to_csv(f, index=False)
    except PermissionError:  # file open in Excel (Windows lock): write a copy instead of failing the keyword
        f = RES / "summary_unlocked_copy.csv"
        summ.to_csv(f, index=False)
        log(f"WARNING results/summary.csv is locked (open in Excel?); wrote {f.name}; close it and rerun")
    md_cols = ["rank", "keyword", "docs_extracted", "paragraphs", "languages", "clusters", "meaningful_clusters",
               "unclustered_share", "expansion_terms", "foreign_terms", "minutes_total"]
    lines = ["| " + " | ".join(md_cols) + " |", "|" + "---|" * len(md_cols)]
    for r in summ[md_cols].itertuples(index=False):
        lines.append("| " + " | ".join(str(v).replace("|", "/") for v in r) + " |")
    try:
        (RES / "summary.md").write_text("\n".join(lines) + "\n")
    except PermissionError:
        log("WARNING results/summary.md is locked; not updated")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("keywords", nargs="?", default=str(ROOT / "data/concept_search_keywords.csv"),
                    help="keyword .csv (default: data/concept_search_keywords.csv) or .txt, one per line")
    ap.add_argument("--n-docs", type=int, default=1000)
    ap.add_argument("--limit", type=int, help="only the first N keywords")
    a = ap.parse_args()
    for sub in ["clusters", "terms", "logs"]:
        (RES / sub).mkdir(parents=True, exist_ok=True)
    if not os.environ.get("APERTUS_SEARCH_API_KEY"):
        keyfile = Path.home() / ".config/apertus/api_key"
        if keyfile.exists():
            os.environ["APERTUS_SEARCH_API_KEY"] = keyfile.read_text().strip()

    jobs, variants, ranks = [], {}, {}
    if a.keywords.endswith(".csv"):
        kdf = pd.read_csv(a.keywords)
        for r in kdf.itertuples():
            kw = str(r.keyword).strip()
            jobs.append((kw, "phrase" if re.search(r"[\s-]", kw) else "all"))
            v = getattr(r, "variants_de_fr", "")
            ranks[kw] = getattr(r, "rank", None)
            variants[kw] = [x.strip() for x in str(v).split(";") if x.strip() and str(v) != "nan"]
    else:
        for line in Path(a.keywords).read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                kw, _, mode = line.partition("|")
                jobs.append((kw.strip(), mode.strip() or "all"))
    if a.limit:
        jobs = jobs[:a.limit]
    run_id = f"batch_n{a.n_docs}"  # fixed id: a rerun resumes the same extraction
    log(f"{len(jobs)} keywords: {[k for k, _ in jobs]}; {a.n_docs} docs each")

    def mode_of(q):
        return "phrase" if re.search(r"[\s-]", q) else "all"

    def raw_paths(q, rid):
        base = ROOT / f"data/raw/{slugify(q)}/{rid}"
        return base.with_name(base.name + ".jsonl.gz"), base.with_name(base.name + ".manifest.json")

    def is_done(manifest):
        return manifest.exists() and json.loads(manifest.read_text()).get("status") == "done"

    var_id = f"batch_n{N_VARIANT_DOCS}"
    # Phase 1: extraction for all keywords and their variants (needs the index / VPN)
    for kw, mode in jobs:
        for q, n, rid, md, stage in [(kw, a.n_docs, run_id, mode, "extract")] + \
                [(v, N_VARIANT_DOCS, var_id, mode_of(v), "extract_variant") for v in variants.get(kw, [])]:
            if is_done(raw_paths(q, rid)[1]):
                continue
            log(f"[{kw}] {stage}: {q}")
            try:
                s = run([PY, "extract.py", "--query", q, "--n-docs", str(n), "--mode", md, "--run-id", rid,
                         "--out-dir", str(ROOT / "data/raw")])
                record_time(kw, stage if q == kw else f"{stage}:{q}", s, "ok")
            except subprocess.CalledProcessError as e:
                record_time(kw, stage, 0, f"FAILED {e.returncode}")
                log(f"[{kw}] {stage} {q} FAILED (rerun to resume)")

    # Phase 2: processing per keyword (CPU only)
    rows = []
    for kw, mode in jobs:
        slug = slugify(kw)
        raw, manifest = raw_paths(kw, run_id)
        if not is_done(manifest):
            log(f"[{kw}] skipped: extraction not complete")
            continue
        var_raws = [raw_paths(v, var_id)[0] for v in variants.get(kw, [])  # variants with 0 matches have no file
                    if is_done(raw_paths(v, var_id)[1]) and raw_paths(v, var_id)[0].exists()]
        d = ROOT / f"data/processed/{slug}/{run_id}{'_var' if var_raws else ''}"
        total = 0.0
        try:
            for stage, out, cmd in [
                ("paragraphs", d / "paragraphs.parquet",
                 [PY, "paragraphs.py", str(raw), *map(str, var_raws), "--out", str(d)]),
                ("embed", d / "embeddings.npy", [PY, "embed.py", str(d)]),
                ("cluster", d / "topics.csv", [PY, "cluster.py", str(d)]),
            ]:
                if out.exists():
                    continue
                log(f"[{kw}] {stage}")
                s = run(cmd)
                total += s
                record_time(kw, stage, s, "ok")
            label_csvs = sorted(d.glob("labels_*_v*.csv"))
            n_topics = json.loads((d / "cluster.meta.json").read_text())["n_topics"]
            lmeta = sorted(d.glob("labels_*_v*.meta.json"))
            lm = json.loads(lmeta[-1].read_text()) if lmeta else {}
            if not lm or lm["clusters_labeled"] < lm.get("clusters_selected", n_topics):
                ensure_server()
                log(f"[{kw}] label up to {n_topics} clusters (largest {MAX_LABEL_CLUSTERS} + other-language)")
                s = run([PY, "label.py", str(d), "--max-clusters", str(MAX_LABEL_CLUSTERS), "--server", SERVER])
                total += s
                record_time(kw, "label", s, "ok")
                label_csvs = sorted(d.glob("labels_*_v*.csv"))
            t = pd.read_csv(RES / "timing.csv")
            t = t[(t["keyword"] == kw) & (t["status"] == "ok")].drop_duplicates("stage", keep="last")
            # labeling wall time includes laptop sleep: use the per-cluster compute times instead
            ljson = list((d / "labels").glob("*/v*/topic_*.json"))
            if ljson:
                lab = sum(min(json.loads(p.read_text()).get("seconds", 0), 300) for p in ljson)
                t.loc[t["stage"] == "label", "seconds"] = lab
            rows.append(summarize(kw, mode, manifest, d, label_csvs[-1], t["seconds"].sum(),
                                  variants.get(kw, []), ranks.get(kw)))
            log(f"[{kw}] done: {rows[-1]['clusters']} clusters, terms: {rows[-1]['expansion_terms']}")
            write_summary(rows)
        except Exception as e:  # one keyword failing must not stop the others
            record_time(kw, "pipeline", total, f"FAILED {type(e).__name__}")
            log(f"[{kw}] FAILED: {type(e).__name__}: {e} (rerun to resume)")

    write_summary(rows)
    log("ALL DONE")


if __name__ == "__main__":
    main()
