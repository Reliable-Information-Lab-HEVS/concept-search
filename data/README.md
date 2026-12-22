# Data

Inputs and intermediate files of the pipeline. Final results are in [`../results/`](../results/).

> **In git:** everything here except two kinds of large files that can be recreated, so a `git clone` brings all
> documents, paragraphs, clusters and labels (about 240 MB). Not in git:
> - the embedding matrices, already deleted to save space; `embed.py` recreates them;
> - the interactive cluster maps `topics_map.html` (290 MB); these exist only on the machine that ran the
>   pipeline.

| Path | Content |
|---|---|
| `concept_search_keywords.csv` | The 50 seed keywords: rank, keyword, known German/French variants, category, relevance |
| `keywords_status.csv` | The same 50 keywords, plus what was run: `status` (done / skipped / no data), `variants_used`, `docs_per_query` |
| `raw/` | Step 1: documents extracted from the index (137 MB) |
| `processed/` | Steps 2–5: paragraphs, clusters, LLM labels (380 MB) |

## raw/: extracted documents

One folder per query: 50 keywords and 95 variants, plus `drone/` from the pilot.

| File | Content |
|---|---|
| `batch_n1000.jsonl.gz` | 1000 documents for a keyword. Fewer if the index has fewer matches, e.g. *Starlink military* has 50. |
| `batch_n200.jsonl.gz` | 200 documents for a variant |
| `*.manifest.json` | Query parameters, the exact number of matches in the index (`count`), the sampled ranks, any failures |
| `*.log` | Request log |

Each line of a `.jsonl.gz` file is one document with these fields: `query, id, rank, score, datasets, language,
date, urls, text, snippet`. `rank` is the document's position in the index ranking. The sample is spread over ranks
1–10,000.

Six queries have 0 matches, so their folders contain only a manifest:
- 2 keywords: *swiss neutrality arms* and *portable fuel cell soldier*.
- 4 variants, including *Securiton drone detection*.

Raw documents also exist for keywords that were extracted but then skipped (e.g. OSINT, ransomware).

## processed/&lt;keyword&gt;/&lt;run&gt;/: pipeline stages

One folder per processed keyword (44), plus the two pilot runs. The run name says what was used:
- `batch_n1000_var`: the keyword's 1000 documents plus its variant samples.
- `batch_n1000`: the keyword's documents only (Securiton, whose variant has 0 matches).

| File | Stage | Content |
|---|---|---|
| `paragraphs.parquet` (+ `.stats.json`) | 2 | One row per paragraph: `doc_id`, `rank`, `role` (keyword / neighbor), `text`, `language`, `source_query`, … |
| `embeddings.meta.json` | 3 | Model and settings. The embedding matrices (`embeddings.npy`, 440 MB) were deleted to save space; `python embed.py <dir>` recreates one in a few minutes |
| `topics.csv` | 4 | One row per cluster: size, neighbor share, languages, top words, example paragraphs (topic −1 = unclustered) |
| `assignments.parquet` | 4 | Cluster of every paragraph |
| `cluster.meta.json` | 4 | Parameters, number of clusters, unclustered share (overall / keyword / neighbor) |
| `topics_map.html` | 4 | Interactive 2D map of the paragraphs (open in a browser) |
| `labels/<model>/<prompt>/topic_<n>.json` | 5 | Per cluster: full prompt, raw LLM answer, parsed answer, time taken |
| `labels_<model>_<prompt>.csv` (+ `.meta.json`) | 5 | All labels of the keyword |

Pilot runs from 2026-12-10, used for the "how many documents" study (`code/saturation.py`):
- `sicpa/20261210T150537Z/`
- `drone/20261210T150559Z/`

They have no labels. SICPA's batch extraction exists in `raw/sicpa/` but was not processed again.
