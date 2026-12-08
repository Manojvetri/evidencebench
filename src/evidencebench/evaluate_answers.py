"""Evaluate the running answer API on labeled runbook questions."""

import argparse
import json
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from .evaluate import SAMPLE_DATA, Case, load_cases

_UNANSWERABLE = (
    "How much does the premium response cache cost?",
    "Does the generation queue offer priority scheduling for paid accounts?",
    "What email address should I use to request access to the model dashboard?",
    "What is the Harbor team's office address?",
)


def request_answer(question: str, port: int, top_k: int) -> list[dict]:
    connection = HTTPConnection("127.0.0.1", port, timeout=90)
    try:
        connection.request(
            "POST", "/answer", json.dumps({"query": question, "top_k": top_k}),
            {"Content-Type": "application/json"},
        )
        response = connection.getresponse()
        if response.status != 200:
            raise ValueError(f"The answer API returned HTTP {response.status}.")
        return json.loads(response.read())["evidence"]
    finally:
        connection.close()


def score_answer(case: Case, evidence: list[dict]) -> str:
    if not evidence:
        return "abstained"
    if any(
        item["source"] == case.expected_source
        and case.evidence.casefold() in item["quote"].casefold()
        for item in evidence
    ):
        return "matched_label"
    return "missed_label"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--top-k", type=int, choices=range(1, 11), default=3)
    parser.add_argument("--cases", type=Path, default=SAMPLE_DATA / "cases.json")
    args = parser.parse_args()
    try:
        cases = load_cases(args.cases)
        answerable = [
            {
                "question": case.question,
                "result": score_answer(case, request_answer(case.question, args.port, args.top_k)),
            }
            for case in cases
        ]
        unanswerable = [
            {
                "question": question,
                "result": "unexpected_quote" if request_answer(question, args.port, args.top_k)
                else "abstained",
            }
            for question in _UNANSWERABLE
        ] if args.cases == SAMPLE_DATA / "cases.json" else []
    except (OSError, HTTPException, ValueError, KeyError) as error:
        parser.error(str(error))

    print(json.dumps(
        {
            "top_k": args.top_k,
            "matched_labels": sum(item["result"] == "matched_label" for item in answerable),
            "labeled_questions": len(answerable),
            "unsupported_abstentions": sum(item["result"] == "abstained" for item in unanswerable),
            "unsupported_questions": len(unanswerable),
            "cases": answerable + unanswerable,
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
