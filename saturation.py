#!/usr/bin/env python3
"""How many documents per keyword are enough? Topic saturation on subsets of one processed run.

    python saturation.py data/processed/sicpa/20261210T150537Z [--sizes 50 100 200 500 1000] [--seeds 3]
    -> <dir>/saturation.csv   one row per (n_docs, seed)
       <dir>/saturation_summary.csv   mean per n_docs

For each subset size n: sample n documents (several random seeds), cluster only their paragraphs with the
same UMAP + HDBSCAN settings as cluster.py (re-uses the saved embeddings, no re-embedding), and count how
many topics of the full run are *recovered*: a full-run topic counts as recovered if at least
MIN_HIT of its paragraphs are in the subset and most of those land in one single subset cluster.
Also reports the number of subset clusters and the unclustered share.
Crash-safe: each (n, seed) result is appended to saturation.csv as soon as it is done; reruns skip them.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

MIN_HIT = 5        # full-run topic needs >= this many paragraphs in the subset to be judged
MAJORITY = 0.5     # ... and > this share of them in one single subset cluster


def cluster(emb, n_neighbors=15, n_components=5, seed=42):
    from hdbscan import HDBSCAN
    from umap import UMAP
    n = len(emb)
    mcs = max(5, min(30, n // 100))  # same default rule as cluster.py
    red = UMAP(n_neighbors=min(n_neighbors, n - 1), n_components=n_components, min_dist=0.0,
               metric="cosine", random_state=seed).fit_transform(emb)
    return HDBSCAN(min_cluster_size=mcs, metric="euclidean",
                   cluster_selection_method="eom").fit_predict(red), mcs


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir")
    ap.add_argument("--sizes", type=int, nargs="+", default=[50, 100, 200, 500, 1000])
    ap.add_argument("--seeds", type=int, default=3)
    a = ap.parse_args()

    d = Path(a.dir)
    paras = pd.read_parquet(d / "paragraphs.parquet")
    emb = np.load(d / "embeddings.npy")
    full = pd.read_parquet(d / "assignments.parquet")["topic"].to_numpy()
    assert len(paras) == len(emb) == len(full)
    docs = paras["doc_id"].unique()
    full_topics = sorted(set(full) - {-1})
    out = d / "saturation.csv"
    done = set()
    if out.exists():
        prev = pd.read_csv(out)
        done = set(zip(prev["n_docs"], prev["seed"]))

    for n in a.sizes:
        n = min(n, len(docs))
        for seed in range(a.seeds if n < len(docs) else 1):  # the full set needs only one run
            if (n, seed) in done:
                continue
            t0 = time.time()
            rng = np.random.default_rng(seed)
            pick = set(rng.choice(docs, size=n, replace=False))
            mask = paras["doc_id"].isin(pick).to_numpy()
            sub_labels, mcs = cluster(emb[mask])
            sub_full = full[mask]
            recovered = 0
            for t in full_topics:
                lab = sub_labels[sub_full == t]
                if len(lab) < MIN_HIT:
                    continue
                vals, cnt = np.unique(lab[lab != -1], return_counts=True)
                if len(cnt) and cnt.max() / len(lab) > MAJORITY:
                    recovered += 1
            row = {"n_docs": n, "seed": seed, "n_paragraphs": int(mask.sum()),
                   "min_cluster_size": mcs, "n_clusters": int(len(set(sub_labels) - {-1})),
                   "unclustered_share": round(float((sub_labels == -1).mean()), 3),
                   "full_topics": len(full_topics), "full_topics_recovered": recovered,
                   "recovered_share": round(recovered / len(full_topics), 3),
                   "seconds": round(time.time() - t0, 1)}
            pd.DataFrame([row]).to_csv(out, mode="a", header=not out.exists(), index=False)
            print(json.dumps(row), flush=True)

    res = pd.read_csv(out)
    summ = res.groupby("n_docs").mean(numeric_only=True).drop(columns="seed").round(3)
    summ.to_csv(d / "saturation_summary.csv")
    print(summ.to_string())


if __name__ == "__main__":
    main()
