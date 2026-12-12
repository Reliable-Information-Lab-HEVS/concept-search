#!/usr/bin/env python3
"""Embed paragraphs with multilingual-e5-small (CPU). Resumable.

    python embed.py data/processed/sicpa/20261210T145844Z
    -> <dir>/embeddings.npy  (float32, n_paragraphs x 384, L2-normalized, row = paragraphs.parquet row)
       <dir>/embeddings.meta.json

Embeds in chunks of CHUNK paragraphs; each finished chunk is saved to <dir>/emb_chunks/,
so an interrupted run continues where it stopped. Uses the "query: " prefix, which the
e5 model card recommends for symmetric tasks such as clustering.
"""

import os
import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "intfloat/multilingual-e5-small"
PREFIX = "query: "
CHUNK = 1000
BATCH = 32
MAX_SEQ = 512


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dir", help="data/processed/<slug>/<run_id> (contains paragraphs.parquet)")
    a = ap.parse_args()

    d = Path(a.dir)
    df = pd.read_parquet(d / "paragraphs.parquet")
    texts = [PREFIX + t for t in df["text"]]
    n = len(texts)
    chunks_dir = d / "emb_chunks"
    chunks_dir.mkdir(exist_ok=True)
    n_chunks = (n + CHUNK - 1) // CHUNK

    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(MODEL, device=os.environ.get("EMBED_DEVICE"))  # default: GPU if available
    model.max_seq_length = MAX_SEQ

    t0 = time.time()
    for c in range(n_chunks):
        path = chunks_dir / f"{c:05d}_of_{n_chunks:05d}.npy"
        if path.exists():
            continue
        lo, hi = c * CHUNK, min(n, (c + 1) * CHUNK)
        tc = time.time()
        emb = model.encode(texts[lo:hi], batch_size=BATCH, normalize_embeddings=True,
                           convert_to_numpy=True, show_progress_bar=False).astype(np.float32)
        np.save(path, emb)
        done = hi
        rate = (hi - lo) / (time.time() - tc)
        eta = (n - done) / rate if rate else 0
        print(f"chunk {c + 1}/{n_chunks}: paragraphs {lo}-{hi - 1} "
              f"({rate:.0f}/s, ~{eta / 60:.1f} min left)", flush=True)

    emb = np.concatenate([np.load(chunks_dir / f"{c:05d}_of_{n_chunks:05d}.npy")
                          for c in range(n_chunks)])
    assert emb.shape[0] == n, (emb.shape, n)
    np.save(d / "embeddings.npy", emb)
    meta = {"model": MODEL, "prefix": PREFIX, "max_seq_length": MAX_SEQ, "normalized": True,
            "n": n, "dim": int(emb.shape[1]), "seconds_this_run": round(time.time() - t0, 1)}
    (d / "embeddings.meta.json").write_text(json.dumps(meta, indent=2))
    for f in chunks_dir.iterdir():
        f.unlink()
    chunks_dir.rmdir()
    print(json.dumps(meta, indent=2))
    print(f"-> {d / 'embeddings.npy'}")


if __name__ == "__main__":
    main()
