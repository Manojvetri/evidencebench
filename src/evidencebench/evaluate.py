"""Evaluate evidence retrieval against labeled questions."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

from .retrieval import SearchIndex

SAMPLE_DATA = Path(__file__).parent / "sample_data"


@dataclass(frozen=True)
class Case:
    question: str
    expected_source: str
    evidence: str


def load_cases(path: Path) -> list[Case]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError("Cases must be a non-empty JSON array.")
    cases = []
    for number, item in enumerate(data, start=1):
        fields = ("question", "expected_source", "evidence")
        if not isinstance(item, dict) or any(
            not isinstance(item.get(field), str) or not item[field].strip()
            for field in fields
        ):
            raise ValueError(f"Case {number} must provide {', '.join(fields)}.")
        cases.append(Case(*(item[field].strip() for field in fields)))
    return cases


def evaluate(index: SearchIndex, cases: list[Case], top_k: int) -> dict:
    if not cases:
        raise ValueError("Provide at least one evaluation case.")
    if not 1 <= top_k <= 10:
        raise ValueError("top_k must be between 1 and 10.")

    results = []
    for case in cases:
        hits = index.search(case.question, limit=top_k)
        rank = next(
            (
                position
                for position, hit in enumerate(hits, start=1)
                if hit.source == case.expected_source
                and case.evidence.casefold() in hit.text.casefold()
            ),
            None,
        )
        results.append(
            {
                "question": case.question,
                "expected_source": case.expected_source,
                "rank": rank,
                "retrieved": [hit.citation_id for hit in hits],
            }
        )

    ranks = [result["rank"] for result in results if result["rank"] is not None]
    return {
        "questions": len(cases),
        "top_k": top_k,
        "recall_at_k": round(len(ranks) / len(cases), 4),
        "mrr_at_k": round(sum(1 / rank for rank in ranks) / len(cases), 4),
        "results": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=SAMPLE_DATA / "corpus")
    parser.add_argument("--cases", type=Path, default=SAMPLE_DATA / "cases.json")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    try:
        report = evaluate(
            SearchIndex.from_directory(args.corpus), load_cases(args.cases), args.top_k
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))
    print(json.dumps(report, indent=2, ensure_ascii=True))


if __name__ == "__main__":
    main()
