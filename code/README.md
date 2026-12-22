# Method and code

The idea: documents that contain a keyword also talk about the concept *around* it — systems, organisations,
events, legal terms, the same idea in other languages. If we collect many such documents, group their content by
meaning and name each group, the names and characteristic terms of the groups are new search terms for the concept.

<p align="center"><img src="pipeline.png" width="800" alt="Concept search pipeline loop"></p>

The code automates the purple steps (one pass, seed keyword to proposed terms). The analyst review and feeding the
kept terms back in as new seed keywords (the loop) are done by hand for now: pass the kept terms as a new keyword
list to `batch.py`.

```
            extract.py         paragraphs.py          embed.py           cluster.py          label.py           batch.py
seed ──► 1000 documents ──► keyword + neighbor ──► 384-dim vectors ──► 10–100 clusters ──► label, noise flag, ──► 5–15
keyword  (+200 per variant)    paragraphs          (multilingual)      (BERTopic)          search terms (LLM)     terms
```

## The algorithm, step by step

**1. Extract documents** — `extract.py`
Query the Apertus search index for the seed keyword (exact phrase for multi-word keywords) and take **1000
documents**. They are not just the top hits: the sample is spread evenly over the reachable ranking (the index
returns at most the first 10,000 ranks), so it covers more of how the keyword is used. Code datasets are excluded;
duplicates are dropped. If known German/French **variants** of the keyword are given (e.g. *Drohnenabwehr*,
*lutte anti-drones* for *counter-drone*), 200 extra documents are taken per variant, so that the sample also
contains other languages.
Why 1000: on a test keyword, 50 documents recovered 44 % of the topics found with ~800 documents, 500 recovered
82 % (`saturation.py`).

**2. Paragraphs** — `paragraphs.py`
Split each document into paragraphs (200–1500 characters), drop junk (very short, mostly non-letters, tables), and
keep the paragraphs that **contain the keyword**, plus **one neighbor paragraph on each side**. Neighbors are where
the concept appears *without* the word (on average 43 % of the kept paragraphs). Exact duplicate paragraphs across
documents (boilerplate, copies) are dropped. Result: ~550–17,000 paragraphs per keyword (median ~5,600).

**3. Embeddings** — `embed.py`
Each paragraph becomes a vector with `intfloat/multilingual-e5-small`. The model is multilingual, so paragraphs
about the same thing in different languages end up close to each other.

**4. Clusters** — `cluster.py`
BERTopic: UMAP reduces the vectors to 5 dimensions, HDBSCAN groups dense regions into clusters, c-TF-IDF gives the
most characteristic words per cluster (seed keyword and stopwords of 9 languages removed). Minimum cluster size =
1 % of the paragraphs (10–100). Paragraphs that fit no cluster stay **unclustered** (median 34 %; reported for every
run). Collapse guard: if one cluster takes more than 40 % of the paragraphs, the minimum size is halved and, if that
does not help, HDBSCAN switches to *leaf* selection (finer clusters).

**5. Labels and search terms** — `label.py`
For each cluster, a small open LLM (**Qwen3-4B**, run locally) reads the top words and 8 example paragraphs (each
with its language code) and returns JSON: a short label, a one-sentence description, whether the cluster is
**noise** (job ads, cookie text, spam, vendor lists…), 3–6 **search terms**, and its confidence. The prompt asks
for distinctive terms (names, products, programs, places; no generic words) and for terms in the paragraphs' own
languages, untranslated. Terms containing the seed keyword or a given variant are removed. To save time, only the
30 largest clusters plus every cluster in another language are labeled.

**6. Expansion terms** — `batch.py`
From the non-noise clusters, ordered by size: first one term from every cluster in another language than the
keyword's main language (foreign terms help concept search most), then the first and second term of each cluster in
turn, until 15 terms. Result per keyword in `results/terms/<keyword>.csv`, with the cluster each term comes from.

`batch.py` runs all of this for a list of keywords: first all extractions (the only step that needs the index),
then steps 2–6 per keyword, and writes the result tables (see [`../results/`](../results/)).

## Requirements

- **Index access.** Step 1 needs the Apertus training-data index
  (`https://apertus-search-api.swissai.svc.cscs.ch`). For now it is open only to researchers of large Swiss
  institutions, from inside their network: for HES-SO Valais, through the VPN. Each user needs a personal API key
  (`aps_...`), set as `APERTUS_SEARCH_API_KEY`. **Never write the key into a file of this repository.** An HTTP 403
  usually means the VPN is not connected; 401 means the key is missing or wrong.
- **Compute.** Steps 2–6 do not need the index, so extraction can run on a machine with index access and the rest
  elsewhere. Run steps 3 (embedding) and 5 (labeling) on a **cluster with dedicated GPUs**:
  - `embed.py` uses the GPU automatically.

## Running it

```bash
pip install -r requirements.txt
export APERTUS_SEARCH_API_KEY=aps_...     # personal key for the Apertus index; never commit it
                                          # the index is reachable only from the HES network / VPN

# an OpenAI-compatible LLM server for step 5: llama.cpp on a laptop ...
llama-server -m Qwen3-4B-Q4_K_M.gguf --jinja -c 8192 --port 8081 &
# ... or vLLM on a GPU cluster
vllm serve Qwen/Qwen3-4B --port 8081 &

cd code
python batch.py --limit 1                                    # quick test: first keyword of the list
nohup python batch.py ../data/concept_search_keywords.csv > ../results/logs/batch.log 2>&1 &   # all keywords
```

The keyword list is a CSV with columns `rank`, `keyword`, `variants_de_fr` (optional, separated by `; `).
To run a few keywords only, pass a CSV with just those rows.

**Crash-safe:** every stage writes its output to disk and is skipped when the output exists; extraction, embedding
and labeling also resume in the middle. After a crash, sleep or reboot, run the same command again.

Settings (environment variables): `LLM_SERVER` (default `http://127.0.0.1:8081`), `EMBED_DEVICE` (default: GPU if
available), `LLAMA_SERVER` / `LLM_MODEL_FILE` (only used to start llama.cpp automatically if no server is running).

Single steps can be run by hand; each script has `--help`:

```bash
python extract.py --query "SICPA" --n-docs 1000
python paragraphs.py ../data/raw/sicpa/<run>.jsonl.gz      # -> ../data/processed/sicpa/<run>/
python embed.py   ../data/processed/sicpa/<run>
python cluster.py ../data/processed/sicpa/<run> [--min-cluster-size 30]
python label.py   ../data/processed/sicpa/<run> [--limit 3 | --dry-run]
python saturation.py ../data/processed/sicpa/<run>          # how many documents are enough
```

## Runtime

Laptop CPU (no GPU), per keyword, median over 44 keywords: **~17 min** (7.9–80 min).

| Stage | Median time |
|---|---|
| Extraction (1000 docs + 200 per variant) | ~1–2 min |
| Paragraphs | < 1 min |
| Embedding | ~2 min |
| Clustering | ~0.5 min |
| Labeling (~30 clusters × ~22 s) | ~11 min |

Labeling dominates; on a GPU with vLLM it drops to seconds per cluster.

## Files

| File | Purpose |
|---|---|
| `batch.py` | Whole pipeline over a keyword list; result tables and timing |
| `extract.py` | Step 1: sample documents for a keyword from the index |
| `apertus_search.py` | Client for the Apertus search API (documented in `apertus_api.md`) |
| `paragraphs.py` | Step 2: keyword and neighbor paragraphs |
| `embed.py` | Step 3: multilingual embeddings |
| `cluster.py` | Step 4: BERTopic clustering, topic words, unclustered share |
| `label.py` | Step 5: LLM labels, noise flag and search terms per cluster |
| `saturation.py` | Study: how many documents per keyword are enough |
| `requirements.txt` | Python packages |
