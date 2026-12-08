# EvidenceBench

EvidenceBench is a FastAPI service for answering questions over local documents. It retrieves relevant passages, asks a local model to select a source excerpt or abstain, and checks the quote against the cited passage before returning it.

## What it does

- Indexes paragraphs from local Markdown and plain-text files when the service starts.
- Ranks matching passages with BM25 and returns their source paths, text and citation IDs.
- Rejects a model's entire answer if any citation is unknown or any quote differs from the cited text.
- Runs an offline benchmark with twelve labeled questions about a fictional LLM inference service, including paraphrases that challenge lexical search.

The included dataset covers request queues, model hosting, response caching and observability. Search and retrieval evaluation run without a model. The AI answer endpoint uses a separate local inference process and requires no hosted API.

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

## Run the AI answer endpoint

Start [llama-server](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md) with a chat-tuned GGUF model such as [Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF).

```sh
llama-server --model qwen2.5-1.5b-instruct-q4_k_m.gguf --alias evidencebench-local --host 127.0.0.1 --port 8080 --ctx-size 8192
```

Set `EVIDENCEBENCH_LOCAL_MODEL` before starting FastAPI. In PowerShell run `$env:EVIDENCEBENCH_LOCAL_MODEL = 'evidencebench-local'`. In Bash run `export EVIDENCEBENCH_LOCAL_MODEL=evidencebench-local`. Then start FastAPI with the command above.

In Swagger UI, send the same queue question to `POST /answer`. An answer contains `status: "answered"` and an `evidence` entry with `citation_id`, `source`, and `quote`. Requests with no retrieved passages, model abstention, or a rejected quote return `status: "insufficient_evidence"` and an empty evidence list. If a request retrieves evidence and the model is unavailable or its response cannot be parsed, the API returns HTTP 503.

EvidenceBench sends the question and numbered excerpts through the loopback interface. The model returns a single excerpt number, or zero to abstain. The application maps that number to source text, checks the quote against the retrieved passage, and fills in the source path itself.

## Measure answer quality

With the local model and FastAPI running:

```sh
python -m evidencebench.evaluate_answers
```

For the bundled corpus, the command checks the twelve labeled questions and four unsupported questions. It counts a label match when at least one returned quote contains the labeled phrase and cites the expected source. It reports abstentions separately from wrong excerpts. The measurement uses the small synthetic corpus and the specific model configuration used for the run.

### Live model results

The FastAPI endpoint was exercised against Qwen2.5-1.5B-Instruct Q4_K_M on llama.cpp with three retrieved passages per request. All 16 automated tests passed separately.

| Check | Observed result |
| --- | --- |
| Expected source and phrase returned | 11 of 12 labeled questions |
| Abstention on questions with no supporting answer | 2 of 4 unsupported questions |

The model abstained on a paraphrase with no lexical match. It also returned genuine but irrelevant passages for the questions about paid priority scheduling and a contact email address. These failures show why source verification and answer relevance are measured separately.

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

BM25 is a reproducible lexical baseline. It can miss paraphrases that share little vocabulary with the source. Exact quote verification checks provenance. It cannot establish whether a real quote answers the question or is factually accurate. The service keeps the corpus in memory and is intended for local evaluation on a small collection.
