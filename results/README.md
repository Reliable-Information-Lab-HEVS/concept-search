# Results

Expansion terms for **44 of the 50 keywords** in [`../data/concept_search_keywords.csv`](../data/concept_search_keywords.csv). The runs were made on a laptop CPU between 11 and 14 December 2026, with prompt v4 and Qwen3-4B.

| File | Content |
|---|---|
| [`summary.md`](summary.md) / `summary.csv` | One row per keyword: documents, paragraphs, languages, clusters, unclustered share, **expansion terms**, foreign-language terms, minutes |
| `terms/<keyword>.csv` | The selected expansion terms. Each term has its source cluster, the cluster's label, size and language, and why it was picked |
| `clusters/<keyword>.csv` | Every labeled cluster, largest first: size, neighbor share, languages, noise flag, LLM label and description, all proposed search terms, top words |
| `timing.csv` | Seconds per keyword and stage, one row per run (wall time) |
| `logs/` | Logs of all batch runs |

## In numbers

- **667 expansion terms** in total, 15 per keyword in most cases.
- **236 terms (35%) come from clusters in a language other than the keyword's main language.** Most are German (92) or French (29); Russian, Spanish, Italian and others also appear.
- Per keyword:

  | measure | median | range |
  |---|---|---|
  | paragraphs | 5,600 | 550–17,000 |
  | clusters | 40 | 11–99 |
  | unclustered paragraphs | 34% | 12–64% |
  | compute time | 17 min | 8–80 min |

## Quality

**Best:** keywords whose concept has concrete names.
- loitering munition: Lancet-1, Shahed-136, Switchblade 300, Harpy drone, Phoenix Ghost UAV.
- autonomous weapon systems: Meaningful Human Control, KI-gesteuerte Waffen, DoD Directive 3000.09.
- Kriegsmaterialgesetz: Affaire Tinner, Dual-Use-Güterliste, Bewilligungskriterien Waffenexport.
- supply chain attack: SolarWinds Orion, Kaseya VSA, 3CX, Software Bill of Materials.
- SIGINT: Funkabwehr MfS, collecte de signaux, Five Eyes.

**Weak:** keywords that mean something else in much of the data.
- wargaming: mostly the game company behind World of Tanks.
- Kudelski: a surname, and the "Nagra" variant.
- military deception: generic variants such as Täuschung.
- SIGINT also has one off-topic cluster, "signal handler" (the Unix signal).

**Known limitations:**
- Some selected terms are generic single words (e.g. "spiel", "contre") or market-report phrases.
- The language tag of a cluster is the language of its most frequent paragraphs, and is sometimes wrong.
- A large foreign-language cluster gives only one term.

## Figures

Seed keyword → selected expansion terms. Green boxes are related concepts; dashed boxes are the same concept in
another language. The figures show a hand-picked subset of each keyword's terms.

| | |
|---|---|
| ![IRIS-T SLM](figures/expansion_iris-t-slm.png) | ![swarm drones](figures/expansion_swarm-drones.png) |
| ![unmanned ground vehicle](figures/expansion_unmanned-ground-vehicle.png) | ![autonomous weapon systems](figures/expansion_autonomous-weapon-systems.png) |
| ![Drohnenabwehr](figures/expansion_drohnenabwehr.png) | |

Drohnenabwehr is the 50-document smoke test of the pipeline, not a full run. Even with 141 paragraphs it finds
Rheinmetall Skyranger, DedroneTracker and EnforceAir.

## Keywords without results

| rank | keyword | reason |
|---|---|---|
| 10, 12, 13 | OSINT, ransomware, critical infrastructure cyberattack | skipped (lower priority) |
| 39 | SICPA | done in the pilot run (data in `../data/processed/sicpa/`) |
| 43 | Swiss neutrality arms | 0 matches as an exact phrase |
| 49 | portable fuel cell soldier | 0 matches as an exact phrase |
