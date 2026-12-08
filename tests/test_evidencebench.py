import tempfile
import unittest
from pathlib import Path

from fastapi.testclient import TestClient

from evidencebench.api import create_app
from evidencebench.evaluate import Case, SAMPLE_DATA, evaluate, load_cases
from evidencebench.retrieval import SearchIndex


class EvidenceBenchTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.corpus = Path(temporary.name)
        (self.corpus / "queue.md").write_text(
            "# Queue\n\nThe bounded queue returns a Retry-After header.\n",
            encoding="utf-8",
        )
        (self.corpus / "cache.txt").write_text(
            "The cache has a five-minute TTL.\n", encoding="utf-8"
        )

    def test_search_returns_a_citable_passage(self) -> None:
        index = SearchIndex.from_directory(self.corpus)
        hits = index.search("bounded queue", limit=1)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0].source, "queue.md")
        self.assertEqual(hits[0].citation_id, "queue.md#1")
        self.assertIn("Retry-After", hits[0].text)

    def test_http_search_contract_and_validation(self) -> None:
        with TestClient(create_app(self.corpus)) as client:
            self.assertEqual(
                client.get("/health").json(),
                {"status": "ok", "document_count": 2, "chunk_count": 2},
            )
            response = client.post("/search", json={"query": "cache TTL", "top_k": 1})
            self.assertEqual(response.status_code, 200)
            result, = response.json()["results"]
            self.assertEqual(result["citation_id"], "cache.txt#1")
            self.assertGreater(result["score"], 0)
            empty = client.post("/search", json={"query": "zebra"})
            self.assertEqual(empty.json(), {"results": []})
            for payload in ({"query": "   "}, {"query": "cache", "top_k": 11}):
                self.assertEqual(client.post("/search", json=payload).status_code, 422)

    def test_benchmark_counts_only_correct_source_and_evidence(self) -> None:
        index = SearchIndex.from_directory(self.corpus)
        cases = [
            Case("cache TTL", "cache.txt", "five-minute TTL"),
            Case("bounded queue", "queue.md", "evidence that is absent"),
        ]
        report = evaluate(index, cases, top_k=1)
        self.assertEqual(report["recall_at_k"], 0.5)
        self.assertEqual(report["mrr_at_k"], 0.5)
        self.assertEqual([result["rank"] for result in report["results"]], [1, None])

    def test_sample_benchmark_retrieves_labeled_passages(self) -> None:
        cases = load_cases(SAMPLE_DATA / "cases.json")
        index = SearchIndex.from_directory(SAMPLE_DATA / "corpus")
        report = evaluate(index, cases, top_k=3)
        self.assertEqual(report["questions"], 12)
        self.assertGreaterEqual(report["recall_at_k"], 0.75)


if __name__ == "__main__":
    unittest.main()
