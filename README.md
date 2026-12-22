# Concept Search on Large-Scale Datasets

Current methods for querying large datasets primarily rely on exact keyword search or embedding-based similarity,
which capture lexical but not conceptual relationships. These approaches leave a critical gap in applications that
require retrieving information expressed in different terminology and different forms to convey the same idea. For
instance, identifying Swiss companies involved with drones may require connecting descriptions that mention specific
locations or defense technologies without explicitly using the word "drone." We define concept search as the
retrieval of content related by underlying meaning rather than explicit wording. This work package aims to explore
and evaluate multiple representations for concept-level similarity as well as design scalable retrieval strategies
that maintain tractable performance on web-scale corpora.

## This repository

A first, fully open and local pipeline: starting from one **seed keyword**, it finds out how the concept behind the
keyword is discussed in the Apertus pretraining data (4.85 B documents), and turns that into **5–15 new search
terms**, including names, programs and terms in other languages that never contain the keyword.

```
seed keyword ─► 1000 documents ─► paragraphs ─► embeddings ─► clusters ─► LLM labels ─► expansion terms
```

Example: `IRIS-T SLM` (a German air-defence system). It leads to related systems and companies, and to the same
concept in other languages (more examples in [`results/`](results/README.md#figures)):

<p align="center"><img src="results/figures/expansion_iris-t-slm.png" width="650" alt="Expansion terms found for IRIS-T SLM"></p>

## Requirements

- **Access to the Apertus training-data index.** The pipeline searches the index of the Apertus LLM pretraining
  data. For now the index is open only to researchers of large Swiss institutions (from HES-SO Valais, the VPN is
  needed), and every user needs a personal API key. The key is read from the environment variable
  `APERTUS_SEARCH_API_KEY` and is never stored in this repository.
- **A GPU cluster for processing.** Extraction is light, but embedding and especially LLM labeling are slow on a
  CPU: about 17 min per keyword on a laptop, mostly labeling. A cluster with dedicated GPUs is recommended for the
  processing.

| Folder | Content |
|---|---|
| [`code/`](code/) | The pipeline, and **[the explanation of the method](code/README.md)** |
| [`data/`](data/) | Keyword list, extracted documents, intermediate files of every stage |
| [`results/`](results/) | Expansion terms for 44 keywords, clusters, summary and timing |
