#!/usr/bin/env python3
"""Label clusters with a local open LLM: name, noise flag, and new search terms per cluster.

Needs an OpenAI-compatible chat server running locally, e.g. llama.cpp's llama-server:
    ~/opt/llama.cpp/llama-server -m ~/models/Qwen3-4B-Q4_K_M.gguf \
        --jinja -c 8192 --port 8081
(on the cluster, a vLLM server with the same API works unchanged: --server http://host:port)

    python label.py data/processed/sicpa/20261210T150537Z [--limit 3]
    -> <dir>/labels/<model>/<prompt_version>/topic_<n>.json   one file per cluster (prompt, raw answer,
                                                              parsed, seconds)
       <dir>/labels_<model>_<prompt_version>.csv   all clusters: topic, size, label, description, is_noise,
                                                   search_terms, confidence
       <dir>/labels_<model>_<prompt_version>.meta.json   model, prompt version, timings (s/cluster)
Search terms that contain the seed keyword are removed (kept in the JSON as dropped_terms_with_keyword).

Crash-safe: each cluster's result is saved as soon as it is done; a rerun skips finished clusters.
Standard library + pandas only (no extra packages).
"""

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

import pandas as pd

PROMPT_VERSION = "v4"  # v1: first test; v2: distinctive terms, foreign terms preferred;
                       # v3: language tag per example, keep foreign terms untranslated
                       # v4: user-given variants of the seed are shown and excluded too
SEED = 42

SYSTEM = (
    "You are an analyst helping to build a concept search over web documents. You are given one cluster of "
    "paragraphs that were found around a seed keyword. Describe what the cluster is about and propose new "
    "search terms that would find documents about the same concept even when the seed keyword is absent. "
    "Answer only with the requested JSON."
)

USER_TEMPLATE = """Seed keyword: "{keyword}"{variants_line}

Most characteristic words of this cluster (the seed keyword itself is removed):
{top_words}

{n_examples} example paragraphs from the cluster ({n_total} paragraphs in total, from {n_docs} documents):
{examples}

Return JSON with these fields:
- "label": a short name for the cluster's topic (max 8 words, English)
- "description": one sentence describing what the paragraphs are about
- "is_noise": true if the cluster is boilerplate or not a real topic (job ads, cookie or terms-of-use text,
  navigation menus, spam, lists of vendor names, text grouped only by language), else false
- "search_terms": 3 to 6 search queries (words or short phrases) that would find documents about this concept even
  when the seed keyword is absent. Rules:
  * never include the seed keyword "{keyword}" itself{variants_rule}
  * be distinctive: specific names, technical terms, programs, products, places; no generic words such as
    "solutions", "business practices", "technology", "security" on their own
  * each term should cover a different aspect; do not repeat the same word in every term
  * if some paragraphs are written in languages other than English (see the language code before each
    paragraph), include terms in those languages exactly as written there; do NOT translate them into English;
    such terms are especially valuable
- "confidence": "high", "medium" or "low"
"""

SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string"},
        "description": {"type": "string"},
        "is_noise": {"type": "boolean"},
        "search_terms": {"type": "array", "items": {"type": "string"}, "minItems": 1, "maxItems": 8},
        "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
    },
    "required": ["label", "description", "is_noise", "search_terms", "confidence"],
}


def post(url, payload, timeout):
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def get(url, timeout=10):
    with urllib.request.urlopen(url, timeout=timeout) as r:
        return json.load(r)


def pick_examples(sub, n, max_chars):
    """Up to n paragraphs from distinct documents, about half neighbors when available."""
    sub = sub.sample(frac=1, random_state=SEED).drop_duplicates("doc_id")
    nb = sub[sub["role"] == "neighbor"]
    kw = sub[sub["role"] == "keyword"]
    n_nb = min(len(nb), n // 2)
    picked = pd.concat([nb.head(n_nb), kw.head(n - n_nb)])
    if len(picked) < n:  # fill up from whatever is left
        picked = pd.concat([picked, sub.drop(picked.index).head(n - len(picked))])
    out = []
    for i, r in enumerate(picked.itertuples(), 1):
        t = " ".join(r.text.split())
        t = t[:max_chars] + (" …" if len(t) > max_chars else "")
        lang = (r.language or "?").split(",")[0]
        out.append(f"[{i}] ({lang}) {t}")
    return "\n".join(out), len(picked)


def parse_answer(text, seeds):
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()
    m = re.search(r"\{.*\}", text, re.S)  # tolerate code fences / extra text
    d = json.loads(m.group(0) if m else text)
    terms = d.get("search_terms") or []
    if isinstance(terms, str):
        terms = [t.strip() for t in terms.split(",")]
    # whole-word match only: "SICPATRACE" is a different index token than "SICPA", so it is kept
    kw = re.compile("|".join(r"(?<!\w)" + r"\W+".join(map(re.escape, re.findall(r"\w+", k))) + r"(?!\w)"
                             for k in seeds), re.I)
    d["search_terms"] = [t.strip() for t in terms if t.strip() and not kw.search(t)]
    d["dropped_terms_with_keyword"] = [t for t in terms if t.strip() and kw.search(t)]
    return d


def slug(s):
    return re.sub(r"[^A-Za-z0-9._-]+", "-", s).strip("-")[:60] or "model"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="data/processed/<slug>/<run_id> (after cluster.py)")
    ap.add_argument("--server", default="http://127.0.0.1:8081", help="OpenAI-compatible server")
    ap.add_argument("--model", help="model name sent to the server / used in file names "
                                    "(default: ask the server)")
    ap.add_argument("--n-examples", type=int, default=8)
    ap.add_argument("--max-chars", type=int, default=600, help="per example paragraph")
    ap.add_argument("--limit", type=int, help="label only the first N clusters (timing test)")
    ap.add_argument("--max-clusters", type=int, default=30,
                    help="label the N largest clusters plus every cluster whose main language differs from the "
                         "keyword's main language (term selection only uses these); 0 = all clusters")
    ap.add_argument("--timeout", type=int, default=900, help="seconds per request")
    ap.add_argument("--dry-run", action="store_true", help="print the first prompt and exit")
    a = ap.parse_args()

    d = Path(a.dir)
    paras = pd.read_parquet(d / "paragraphs.parquet")
    assign = pd.read_parquet(d / "assignments.parquet")
    topics = pd.read_csv(d / "topics.csv")
    stats = json.loads((d / "paragraphs.stats.json").read_text())
    keyword, variants = stats["query"], stats.get("variants", [])
    vlist = ", ".join(f'"{v}"' for v in variants)
    variants_line = f"\nKnown variants of the seed (already searched): {vlist}" if variants else ""
    variants_rule = f" or its known variants ({vlist})" if variants else ""
    df = paras.merge(assign[["para_id", "topic"]], on="para_id")
    todo = topics[topics["topic"] != -1].sort_values("topic")
    if a.max_clusters:
        main_lang = paras["language"].str.split(",").str[0].value_counts().index[0]
        cl_lang = todo["languages"].fillna("?").str.split(":").str[0]
        big = todo.nlargest(a.max_clusters, "n_paragraphs")["topic"]
        todo = todo[todo["topic"].isin(big) | (cl_lang != main_lang)]
    if a.limit:
        todo = todo.head(a.limit)

    def build_prompt(t):
        sub = df[df["topic"] == t.topic]
        examples, n_ex = pick_examples(sub, a.n_examples, a.max_chars)
        return USER_TEMPLATE.format(keyword=keyword, variants_line=variants_line,
                                    variants_rule=variants_rule, top_words=t.top_words, n_examples=n_ex,
                                    n_total=len(sub), n_docs=sub["doc_id"].nunique(),
                                    examples=examples)

    if a.dry_run:
        p = build_prompt(next(todo.itertuples()))
        print(SYSTEM, "\n\n", p, f"\n\n(~{(len(SYSTEM) + len(p)) // 4} tokens)", sep="")
        return

    try:
        models = get(f"{a.server}/v1/models")
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"No LLM server at {a.server} ({e}). Start llama-server first (see --help).")
    model = a.model or models["data"][0]["id"]
    mslug = slug(Path(model).stem)
    out_dir = d / "labels" / mslug / PROMPT_VERSION
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"model {model}; {len(todo)} clusters; results in {out_dir}", flush=True)

    times = []
    for t in todo.itertuples():
        f = out_dir / f"topic_{t.topic:03d}.json"
        if f.exists():
            continue
        prompt = build_prompt(t)
        payload = {
            "model": model, "temperature": 0, "seed": SEED, "max_tokens": 400,
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": prompt}],
            "response_format": {"type": "json_schema",
                                "json_schema": {"name": "cluster_label", "schema": SCHEMA}},
            # Qwen3: no visible "thinking" before the answer (ignored by other chat templates)
            "chat_template_kwargs": {"enable_thinking": False},
        }
        t0 = time.time()
        rec = {"topic": int(t.topic), "model": model, "prompt_version": PROMPT_VERSION,
               "system": SYSTEM, "prompt": prompt}
        for attempt in range(3):
            try:
                res = post(f"{a.server}/v1/chat/completions", payload, a.timeout)
                raw = res["choices"][0]["message"]["content"]
                rec.update(raw=raw, usage=res.get("usage"))
                try:
                    rec["parsed"] = parse_answer(raw, [keyword] + variants)
                except (json.JSONDecodeError, AttributeError) as e:
                    rec["parse_error"] = str(e)
                break
            except (urllib.error.URLError, OSError, KeyError) as e:
                rec["error"] = f"{type(e).__name__}: {e}"
                print(f"  topic {t.topic}: attempt {attempt + 1} failed: {rec['error']}", flush=True)
                time.sleep(5)
        if "raw" not in rec:
            print(f"  topic {t.topic}: giving up (rerun to retry)", flush=True)
            continue
        rec["seconds"] = round(time.time() - t0, 1)
        times.append(rec["seconds"])
        f.write_text(json.dumps(rec, indent=2, ensure_ascii=False))
        p = rec.get("parsed", {})
        left = len(todo) - len(list(out_dir.glob("topic_*.json")))
        print(f"topic {t.topic:3d} ({t.n_paragraphs} paras) {rec['seconds']:5.1f}s  "
              f"{'NOISE ' if p.get('is_noise') else ''}{p.get('label', '?')}  ->  "
              f"{'; '.join(p.get('search_terms', []))}   [~{left * (sum(times) / len(times)) / 60:.1f} "
              f"min left]", flush=True)

    # compile all finished clusters into one table
    rows = []
    for f in sorted(out_dir.glob("topic_*.json")):
        rec = json.loads(f.read_text())
        p = rec.get("parsed", {})
        rows.append({"topic": rec["topic"], "label": p.get("label"),
                     "description": p.get("description"), "is_noise": p.get("is_noise"),
                     "search_terms": "; ".join(p.get("search_terms", [])),
                     "confidence": p.get("confidence"), "seconds": rec.get("seconds"),
                     "parse_error": rec.get("parse_error")})
    lab = pd.DataFrame(rows).merge(
        topics[["topic", "n_paragraphs", "n_docs", "share_neighbor", "top_words"]], on="topic")
    tag = f"{mslug}_{PROMPT_VERSION}"
    lab.to_csv(d / f"labels_{tag}.csv", index=False)
    secs = lab["seconds"].dropna()
    meta = {"model": model, "server": a.server, "prompt_version": PROMPT_VERSION,
            "n_examples": a.n_examples, "max_chars": a.max_chars, "clusters_labeled": len(lab),
            "clusters_total": int((topics["topic"] != -1).sum()),
            "clusters_selected": len(todo), "max_clusters": a.max_clusters,
            "seconds_per_cluster_mean": round(secs.mean(), 1) if len(secs) else None,
            "noise_clusters": int(lab["is_noise"].fillna(False).sum()),
            "parse_errors": int(lab["parse_error"].notna().sum())}
    (d / f"labels_{tag}.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    print(f"-> {d / f'labels_{tag}.csv'}")


if __name__ == "__main__":
    main()
