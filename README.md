# EvidenceBench

EvidenceBench is a FastAPI service that retrieves citable evidence from a local document collection. It isolates the retrieval step of a retrieval-augmented generation (RAG) pipeline so you can measure which passages a model would receive before adding generation.

## What it does

- Indexes paragraphs from local Markdown and plain-text files when the service starts.
- Ranks matching passages with BM25 and returns their source paths, text and citation IDs.
- Runs an offline benchmark with twelve labeled questions about a fictional LLM inference service, including paraphrases that challenge lexical search.

The included dataset covers request queues, model hosting, response caching and observability. It runs locally without API keys or a GPU.

## Run locally

Requires Python 3.11 or newer. After cloning or extracting the project, run these commands from the project root in a virtual environment.

```sh
python -m pip install -e ".[test]"
python -m uvicorn evidencebench.api:app --host 127.0.0.1 --port 8000
```

Open [Swagger UI](http://127.0.0.1:8000/docs) and send a request to `POST /search`.

```json
{
  "query": "When should clients retry after the queue is full?",
  "top_k": 3
}
```

`GET /health` returns the indexed document and chunk counts. Each search result includes a citation ID such as `queue-policy.md#1`. IDs are deterministic for an unchanged corpus. Changing paragraph order can change the IDs. Search scores are ranking scores. A query with no matching terms returns an empty results list.

To use your own corpus, set the `EVIDENCEBENCH_CORPUS` environment variable to a folder of UTF-8 `.md` or `.txt` files before starting the service.

## Measure retrieval quality

```sh
python -m evidencebench.evaluate --top-k 1
python -m evidencebench.evaluate --top-k 3
python -m unittest discover -s tests -v
```

The benchmark counts a passage as correct when its source path matches the label and its text contains the labeled evidence phrase. It reports the rank and retrieved citation IDs for each question.

| Metric | Definition for this dataset |
| --- | --- |
| Recall@k | Fraction of questions whose labeled evidence appears among the first k results |
| MRR@k | Mean reciprocal rank of the first correct result, with misses contributing zero |

### Sample results

| Passages returned | Questions with evidence | Recall@k | MRR@k |
| --- | --- | --- | --- |
| 1 | 10 of 12 | 83.33% | 0.8333 |
| 3 | 11 of 12 | 91.67% | 0.8750 |

For the question about an overly long input, BM25 ranks an observability passage containing “HTTP status” first and the correct passage second. The question about verbatim telemetry shares no useful terms with the labeled passage and returns no matches.

To run a benchmark on your own corpus, pass `--corpus path/to/docs --cases path/to/cases.json`. The cases file is a JSON array. Each case has a `question`, an `expected_source` relative to the corpus root and an `evidence` phrase.

## Design trade-offs

BM25 is a reproducible lexical baseline. It can miss paraphrases that share little vocabulary with the source. The included benchmark is a small synthetic smoke test for the retrieval path. The service keeps the corpus in memory and is intended for local evaluation on a small collection.
