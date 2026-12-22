# Apertus Data Search API

Full-text search over the Apertus pretraining data: about 4.85 billion documents from fineweb,
fineweb-edu, fineweb-2, DCLM, Wikipedia, StarCoder, Europarl and others, served from
Elasticsearch on the CSCS Breithorn cluster.

Base URL: `https://apertus-search-api.swissai.svc.cscs.ch`

## Authentication

Every request under `/api/` needs your personal API key (it starts with `aps_`). Send it as a
header, in either form:

```
X-API-Key: aps_...
Authorization: Bearer aps_...
```

A missing or wrong key returns `401`. Please keep the key private: requests are logged under the
key's name, and a leaked key can only be revoked, not recovered. Ask Alexander if you need a new
one.

## Quick start

```bash
export APERTUS_SEARCH_API_KEY=aps_...          # PowerShell: $env:APERTUS_SEARCH_API_KEY = "aps_..."

python apertus_search.py "one-china principle"
python apertus_search.py "swiss alps" --size 20 --languages de
python apertus_search.py "gradient descent" --datasets wikipedia fineweb-edu
python apertus_search.py "climate policy" --date-from 2020-01-01 --json > hits.json

# exact phrase, allowing one word in between ("prompt injection", "prompt-based injection")
python apertus_search.py "prompt injection" --mode phrase --slop 1

# boolean phrases: contains "large language model" and "jailbreak" or "red teaming",
# but not "video game"
python apertus_search.py --must "large language model" --should jailbreak \
    --should "red teaming" --must-not "video game"

# exact number of matches, no ranking and no 10,000 cap
python apertus_search.py "data poisoning" --languages en --count
```

`--must`, `--should` and `--must-not` can each be repeated. `python apertus_search.py --help`
lists every option.

`apertus_search.py` needs only Python 3.8+, no packages. To use it from your own code, import it:

```python
from apertus_search import search, count

res = search("data poisoning", size=50, languages=["en"])
for hit in res["hits"]:
    print(hit["score"], hit["datasets"], hit["text"][:200])

res = search("prompt injection", mode="phrase", slop=1, must_not=["sql"], datasets=["wikipedia"])
print(count("data poisoning", languages=["en"])["count"])
```

The keyword arguments are the API parameters below, with the same names.

The same request with curl:

```bash
curl -H "X-API-Key: $APERTUS_SEARCH_API_KEY" \
  "https://apertus-search-api.swissai.svc.cscs.ch/api/search?q=one-china+principle&size=5"
```

## Endpoints

### `GET /api/search`

| Parameter | Default | Meaning |
|---|---|---|
| `q` | empty | Search text, matched according to `mode`. Empty matches everything (narrowed by the phrases and filters below). |
| `mode` | `all` | `all`: every word of `q`, in any order. `any`: at least one word. `phrase`: the words of `q` in that order. |
| `slop` | 0 | For phrases (`mode=phrase` and the three lists below): how many word moves are tolerated. 0 is the exact sequence; 1 allows e.g. one extra word in between. |
| `must` | none | Phrase the document must contain. Repeat for several; all are required. |
| `should` | none | Phrases of which the document must contain at least one. Repeat for several. |
| `must_not` | none | Phrase the document must not contain. Repeat for several. |
| `size` | 10 | Hits per page, 1 to 100. |
| `page` | 0 | Zero-based page number. |
| `exact_total` | false | Count every match in `total` instead of stopping at 10,000. Slower on common queries. |
| `languages` | all | Language code filter; repeat for several: `languages=en&languages=de`. Expanded to equivalent codes, and umbrella codes such as `zh` to their member languages (see below). |
| `exact_languages` | false | Filter on exactly the given codes, without expansion. |
| `datasets` | all | Dataset filter; repeat for several: `datasets=wikipedia&datasets=dclm`. |
| `date_from`, `date_to` | none | Crawl date range, `YYYY-MM-DD`. |
| `include_no_lang` | false | With `languages`, also keep documents that have no language tag. |
| `include_no_date` | false | With a date range, also keep documents that have no date. |

Response:

```json
{
  "total": 10000,
  "total_relation": "gte",
  "languages": [],
  "page": 0,
  "size": 5,
  "hits": [
    {
      "id": "ed95edeb...",
      "score": 19.1,
      "datasets": ["fineweb-edu", "fineweb-1"],
      "language": ["en"],
      "date": ["2018-10-22T12:42:14Z"],
      "source_count": 2,
      "sources": [{"dataset": "fineweb-1", "url": "http://...", "date": "...", "language": "en"}],
      "text": "full document text",
      "snippet": "matching passage with <mark>highlighted</mark> terms"
    }
  ]
}
```

Language codes are not uniform across datasets: some use two-letter codes (`en`, `de`), others
three-letter ISO 639-3 codes (`eng`, `deu`, e.g. fineweb-2 and Wikipedia), and some label the
individual language rather than its macrolanguage (Mandarin `cmn`, never `zh`). The API resolves
each requested code with the ISO 639-3 tables, so you can pass any form:

- **A specific language** matches all of its codes, and only itself: `en` matches `en` and `eng`;
  `de` matches `de`, `deu` and `ger`; `cmn` matches only Mandarin.
- **An umbrella code** (ISO macrolanguage) matches itself and every member language: `zh` matches
  Mandarin `cmn`, Cantonese `yue`, Wu `wuu`, Classical Chinese `lzh` and the other Chinese
  languages; `ar` matches Standard Arabic `arb`, Egyptian `arz`, Moroccan `ary` and the other
  varieties; `no` matches Bokmål and Nynorsk.

The response's `languages` field shows the codes actually filtered on. Add `exact_languages=true`
to filter on exactly the codes you pass. `/api/aggregations` lists every code in use.

Matching ignores case, accents and punctuation, so a phrase matches `Prompt-Injection` as well as
`prompt injection`.

`total` stops counting at 10,000; `"total_relation": "gte"` means there are at least that many
matches. For the exact number, set `exact_total=true` or use `/api/count`. The same document can
occur in several datasets; `sources` lists each occurrence.

### `GET /api/count`

The exact number of matching documents, without ranking or the 10,000 cap. Takes the same query
parameters as `/api/search` (everything except `size`, `page` and `exact_total`) and is cheaper
than `exact_total=true`.

```json
{"count": 3236, "exact": true, "languages": ["de", "deu", "ger"]}
```

### `GET /api/similar/{id}`

About five documents similar in wording to the document with that `id`, in the same hit format.

### `GET /api/aggregations`

Document counts per dataset and per language across the whole index. It scans the full index, so
it can take a minute or more. Use it to find valid values for `datasets` and `languages`.

### `GET /api/health`

Index status and total document count.

## Limits

- At most 100 hits per request.
- Phrase queries, the `must`/`should`/`must_not` lists and exact counts can take several minutes
  on common words. Requests are cut off after about 5 minutes; the script waits that long.
- Only the first 10,000 results of a query are reachable: `(page + 1) * size` must not exceed
  10,000, otherwise the request fails with HTTP 500. To go deeper, make the query more specific,
  for example with a dataset, language or date filter.
- The service runs on research infrastructure without an availability guarantee. Please avoid
  heavy parallel scraping.
