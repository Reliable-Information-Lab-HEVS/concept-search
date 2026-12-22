#!/usr/bin/env python3
"""Cluster embedded paragraphs with BERTopic (UMAP + HDBSCAN, c-TF-IDF topic words).

    python cluster.py data/processed/sicpa/20261210T145844Z [--min-cluster-size 10]
    -> <dir>/topics.csv            one row per topic: size, keyword/neighbor share, top words,
                                   3 representative paragraphs  (topic -1 = unclustered)
       <dir>/assignments.parquet   para_id, doc_id, role, topic
       <dir>/cluster.meta.json     parameters and summary
       <dir>/topics_map.html       interactive 2D map of paragraphs (if it can be drawn)

Needs paragraphs.parquet and embeddings.npy from paragraphs.py / embed.py. Fast (minutes);
rerun freely with other parameters. The seed keyword itself is removed from topic words.
"""

import argparse
import json
import re
import unicodedata
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42
MAX_LARGEST = 0.4  # collapse guard: retry with smaller clusters if one cluster has more than this

# sklearn has English only; short lists for the other frequent languages in the data
EXTRA_STOPWORDS = """
der die das den dem des ein eine einer eines einem einen und oder aber nicht ist sind war
waren wird werden wurde wurden hat haben hatte sein auch auf aus bei mit nach von vor zu zum
zur im in an am als wie für fur über uber unter durch sich es er sie wir ihr ich du man so
noch nur schon mehr sehr kann können konnen muss diese dieser dieses dass daß wenn dann
le la les un une des du de et ou mais pas est sont été ete être etre avoir a au aux en dans
par pour sur avec sans ce cette ces qui que quoi dont il elle ils elles nous vous je tu on
se sa son ses leur leurs plus ne y d l qu c s n
el los las lo una unos unas y o pero no es son fue ser del al en por para con sin que se su
sus como más mas este esta estos estas
o os as um uma e ou mas não nao é são sao foi ser do da dos das no na nos nas em por para com
sem que se seu sua como mais
il lo gli i una uno e o ma non è sono di del della dei delle al alla in con per su che si
come più piu
www http https com html php amp nbsp pii email
yang dan di ini itu dengan untuk dari dalam tidak akan pada juga ada atau bisa dapat lebih saat karena oleh
sebagai telah agar jika kami anda mereka kita
и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было
вот от меня еще нет о из ему теперь когда даже ну вдруг ли если уже или ни быть был него до вас нибудь
для также которые это этого при
ve bir bu da de ile için icin olarak gibi daha çok cok en ne o şu su ki mi ya veya ise kadar sonra
"""


def fold(s):
    s = unicodedata.normalize("NFKD", s.lower())
    return "".join(c for c in s if not unicodedata.combining(c))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="data/processed/<slug>/<run_id>")
    ap.add_argument("--min-cluster-size", type=int,
                    help="HDBSCAN min_cluster_size (default: n/100, clamped to 10..100; "
                         "fewer than 1000 paragraphs: 5..)")
    ap.add_argument("--min-samples", type=int,
                    help="HDBSCAN min_samples (default: = min_cluster_size; lower = fewer outliers)")
    ap.add_argument("--n-neighbors", type=int, default=15, help="UMAP n_neighbors")
    ap.add_argument("--n-components", type=int, default=5, help="UMAP dimensions")
    a = ap.parse_args()

    d = Path(a.dir)
    df = pd.read_parquet(d / "paragraphs.parquet")
    emb = np.load(d / "embeddings.npy")
    assert len(df) == len(emb), (len(df), emb.shape)
    n = len(df)
    stats = json.loads((d / "paragraphs.stats.json").read_text())
    query = stats["query"]

    from bertopic import BERTopic
    from bertopic.vectorizers import ClassTfidfTransformer
    from hdbscan import HDBSCAN
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
    from umap import UMAP

    # scales with data size so big runs do not explode into ~100 tiny topics (drone: 98 with cap 30)
    mcs = a.min_cluster_size or (max(5, n // 100) if n < 1000 else max(10, min(100, n // 100)))
    n_neighbors = min(a.n_neighbors, n - 1)
    seeds = [query] + stats.get("variants", [])
    kw_words = {fold(w) + suf for q in seeds for w in re.findall(r"\w+", q) for suf in ("", "s", "es")}
    stop = sorted({fold(w) for w in ENGLISH_STOP_WORDS} | set(EXTRA_STOPWORDS.split())
                  | kw_words)

    texts = df["text"].tolist()
    attempts = []
    method, mcs0 = "eom", mcs
    while True:
        umap_model = UMAP(n_neighbors=n_neighbors, n_components=a.n_components, min_dist=0.0,
                          metric="cosine", random_state=SEED)
        hdbscan_model = HDBSCAN(min_cluster_size=mcs, min_samples=a.min_samples,
                                metric="euclidean", cluster_selection_method=method,
                                prediction_data=True)
        vectorizer = CountVectorizer(stop_words=stop, strip_accents="unicode", lowercase=True,
                                     ngram_range=(1, 2), min_df=1 if n < 1000 else 2,
                                     token_pattern=r"(?u)\b[^\W\d_]{2,}\b")
        topic_model = BERTopic(umap_model=umap_model, hdbscan_model=hdbscan_model,
                               vectorizer_model=vectorizer,
                               ctfidf_model=ClassTfidfTransformer(reduce_frequent_words=True),
                               top_n_words=10, calculate_probabilities=False, verbose=False,
                               language="multilingual")  # "english" strips non-ASCII letters
        topics, _ = topic_model.fit_transform(texts, embeddings=emb)
        t = np.asarray(topics)
        largest = np.bincount(t[t >= 0]).max() / n if (t >= 0).any() else 0.0
        attempts.append({"method": method, "min_cluster_size": mcs, "n_topics": int(len(set(t) - {-1})),
                         "largest_share": round(float(largest), 3)})
        # collapse guard: homogeneous keywords (e.g. counter-drone) can merge into one giant
        # cluster with HDBSCAN "eom"; then halve min_cluster_size and try again
        if largest <= MAX_LARGEST or a.min_cluster_size or method == "leaf":
            break
        print(f"largest cluster {largest:.0%} > {MAX_LARGEST:.0%} at {method} min_cluster_size={mcs}; retrying")
        if mcs > 10:
            mcs = max(10, mcs // 2)
        else:  # still collapsed at the smallest size: "leaf" takes the fine clusters instead of the top split
            method, mcs = "leaf", max(10, mcs0 // 2)
    df["topic"] = topics

    info = topic_model.get_topic_info()
    rows = []
    for t in sorted(df["topic"].unique()):
        sub = df[df["topic"] == t]
        words = [w for w, _ in (topic_model.get_topic(t) or [])]
        reps = (topic_model.representative_docs_ or {}).get(t, [])
        if t == -1:  # no representatives for outliers: show a few random ones
            reps = sub.sample(min(3, len(sub)), random_state=SEED)["text"].tolist()
        rows.append({
            "topic": int(t), "n_paragraphs": len(sub), "n_docs": sub["doc_id"].nunique(),
            "share_neighbor": round((sub["role"] == "neighbor").mean(), 3),
            "top_words": ", ".join(words),
            **{f"example_{i + 1}": " ".join(r.split())[:500] for i, r in enumerate(reps[:3])},
            "languages": ", ".join(f"{k}:{v}" for k, v in
                                   sub["language"].value_counts().head(4).items()),
        })
    topics_df = pd.DataFrame(rows)
    topics_df.to_csv(d / "topics.csv", index=False)
    df[["para_id", "doc_id", "role", "topic"]].to_parquet(d / "assignments.parquet", index=False)

    n_topics = int((topics_df["topic"] != -1).sum())
    outl = df["topic"] == -1
    meta = {
        "query": query, "n_paragraphs": n, "n_topics": n_topics,
        "outlier_share": round(outl.mean(), 3),
        "outlier_share_keyword": round(outl[df["role"] == "keyword"].mean(), 3),
        "outlier_share_neighbor": (round(outl[df["role"] == "neighbor"].mean(), 3)
                                   if (df["role"] == "neighbor").any() else None),
        "params": {"umap": dict(n_neighbors=n_neighbors, n_components=a.n_components,
                                min_dist=0.0, metric="cosine", random_state=SEED),
                   "hdbscan": dict(min_cluster_size=mcs, min_samples=a.min_samples),
                   "attempts": attempts,
                   "vectorizer": dict(ngram_range=[1, 2], min_df=vectorizer.min_df),
                   "removed_keyword_words": sorted(kw_words)},
    }
    (d / "cluster.meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))

    try:
        from umap import UMAP as UMAP2
        xy = UMAP2(n_neighbors=n_neighbors, n_components=2, min_dist=0.0, metric="cosine",
                   random_state=SEED).fit_transform(emb)
        fig = topic_model.visualize_documents(
            [" ".join(t.split())[:200] for t in texts], reduced_embeddings=xy,
            hide_annotations=False, title=f"{query}: paragraph topics")
        fig.write_html(d / "topics_map.html")
    except Exception as e:  # the map is optional; never fail the run for it
        print(f"(map skipped: {type(e).__name__}: {e})")

    print(json.dumps(meta, indent=2, ensure_ascii=False))
    pd.set_option("display.width", 200, "display.max_colwidth", 90)
    print(topics_df[["topic", "n_paragraphs", "n_docs", "share_neighbor", "top_words"]]
          .to_string(index=False))
    print(f"-> {d / 'topics.csv'}")


if __name__ == "__main__":
    main()
