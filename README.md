# WP2: Concept Search on Large-Scale Datasets

> **Draft** — pilot in progress. Results and timings below are from the first local runs (December 2026).

## Motivation

Current methods for querying large datasets primarily rely on exact keyword search or embedding-based similarity,
which capture lexical but not conceptual relationships. These approaches leave a critical gap in applications that
require retrieving information expressed in different terminology and different forms to convey the same idea. For
instance, identifying Swiss companies involved with drones may require connecting descriptions that mention specific
locations or defense technologies without explicitly using the word "drone." We define concept search as the
retrieval of content related by underlying meaning rather than explicit wording. This work package aims to explore
and evaluate multiple representations for concept-level similarity as well as design scalable retrieval strategies
that maintain tractable performance on web-scale corpora.

## Approach

Starting from one seed keyword, the pipeline discovers how the underlying concept is discussed in the data and turns
that into new search terms, including terms in other languages.

```
seed keyword ──► 1000 documents ──► paragraphs ──► embeddings ──► clusters ──► LLM labels ──► 5–15 new search terms
```

1. **Extract** 1000 documents containing the keyword from the Apertus pretraining-data index (4.85 B documents),
   sampled evenly across the ranking rather than only top hits; code datasets excluded.
2. **Split** into paragraphs and keep those that contain the keyword plus their direct neighbors. Neighbor
   paragraphs show the concept *without* the word.
3. **Embed** paragraphs with `multilingual-e5-small`, so the same idea in different languages lands close together.
4. **Cluster** with BERTopic (UMAP + HDBSCAN); characteristic words per cluster via c-TF-IDF.
5. **Label** each cluster with a small open LLM (`Qwen3-4B`, run locally with llama.cpp): topic name, noise flag,
   and new search terms, preferring terms in the languages found in the cluster.
6. **Select** 5–15 expansion terms per keyword from the largest non-noise clusters.

Everything runs locally on a laptop CPU with open models; no external API.

## First results

| Seed | Example expansion terms found by the pipeline |
|---|---|
| SICPA | seed-to-sale tracking program · quantum dot security inks · DNA-based anti-counterfeiting · traçabilité · marquage · conformidade |
| drone | İHA (Turkish: UAV) · uçuş izni (flight permit) · droni · volo · counter-drone jammers |

- **Documents per keyword:** 50 documents recover only 20–45 % of the topics found with ~1000; 1000 is used as the
  default.
- **Unclustered paragraphs:** 31 % (SICPA) and 42 % (drone) of paragraphs fall into no cluster; reported for every run.

## Usage

```bash
python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
export APERTUS_SEARCH_API_KEY=aps_...        # personal key for the Apertus index (never commit it)

# an OpenAI-compatible LLM server for labeling, e.g. llama.cpp on a laptop ...
llama-server -m Qwen3-4B-Q4_K_M.gguf --jinja -c 8192 --port 8081 &
# ... or vLLM on a GPU cluster
vllm serve Qwen/Qwen3-4B --port 8081 &

python batch.py concept_search_keywords.csv  # all keywords: extract -> paragraphs -> embed -> cluster -> label -> terms
python batch.py concept_search_keywords.csv --limit 1   # quick test on the first keyword
```

`batch.py` writes `results/summary.md` (one row per keyword), `results/<keyword>_terms.csv` (the selected expansion
terms) and `results/timing.csv`. Every stage saves to disk; after a crash or interruption, run the same command again
and it resumes. Settings via environment variables: `LLM_SERVER` (default `http://127.0.0.1:8081`), `EMBED_DEVICE`
(default: GPU if available), `LLAMA_SERVER` / `LLM_MODEL_FILE` (used only to start llama.cpp automatically).
The index is reachable only from inside the HES network / VPN.

Single steps: `extract.py`, `paragraphs.py`, `embed.py`, `cluster.py`, `label.py` (each has `--help`).

## Runtime (laptop CPU, per keyword)

| Step | Time |
|---|---|
| Extraction (1000 docs) | ~0.5 min |
| Paragraphs + embedding | 2–7 min |
| Clustering | ~1 min |
| Labeling (~20–30 clusters × ~21 s) | 7–10 min |
| **Total** | **~15–25 min** |

## Repository

| File | Purpose |
|---|---|
| `extract.py` | Sample documents for a keyword from the index |
| `paragraphs.py` | Split into keyword and neighbor paragraphs |
| `embed.py` | Multilingual embeddings (resumable) |
| `cluster.py` | BERTopic clustering, topic words, unclustered share |
| `label.py` | LLM labels and search terms per cluster |
| `batch.py` | Whole pipeline over a keyword list, crash-safe, with summary and timing |
| `saturation.py` | How many documents per keyword are enough |
| `concept_search_keywords.csv` | The 50 keywords with known German/French variants |
| `minimal_apertus_search_script/` | Client for the Apertus search API |
