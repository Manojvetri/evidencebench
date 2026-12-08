import json
import tempfile
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread
from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from evidencebench.api import create_app
from evidencebench.grounding import AnswerModelError, LocalAnswerModel


class GroundedAnswerTest(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.corpus = Path(temporary.name)
        (self.corpus / "queue.md").write_text(
            "# Queue\n\nWhen the queue is full, the gateway returns HTTP 429.\n",
            encoding="utf-8",
        )
        (self.corpus / "cache.md").write_text(
            "# Cache\n\nA cache entry expires after five minutes.\n",
            encoding="utf-8",
        )
        self.question = "What does the gateway return when the queue is full?"
        self.quote = "the gateway returns HTTP 429"
        self.abstention = {"status": "insufficient_evidence", "evidence": []}

    def answer(self, model: Mock, query: str | None = None, top_k: int = 1):
        with TestClient(create_app(self.corpus, answer_model=model)) as client:
            return client.post(
                "/answer", json={"query": query or self.question, "top_k": top_k}
            )

    def test_valid_quote_is_returned_with_indexed_source(self) -> None:
        model = Mock(return_value=[{"citation_id": "queue.md#1", "quote": self.quote}])

        response = self.answer(model)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json(),
            {
                "status": "answered",
                "evidence": [
                    {"citation_id": "queue.md#1", "source": "queue.md", "quote": self.quote}
                ],
            },
        )
        model.assert_called_once()
        question, passages = model.call_args.args
        self.assertEqual(question, self.question)
        self.assertEqual([passage.citation_id for passage in passages], ["queue.md#1"])

    def test_unknown_or_unretrieved_citation_abstains(self) -> None:
        for citation_id in ("unknown.md#1", "cache.md#1"):
            with self.subTest(citation_id=citation_id):
                model = Mock(
                    return_value=[{"citation_id": citation_id, "quote": self.quote}]
                )

                response = self.answer(model)

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), self.abstention)

    def test_all_evidence_is_withheld_when_any_quote_is_invalid(self) -> None:
        for quote in ("the gateway returns HTTP 200", "The gateway returns HTTP 429", ""):
            with self.subTest(quote=quote):
                model = Mock(
                    return_value=[
                        {"citation_id": "queue.md#1", "quote": self.quote},
                        {"citation_id": "queue.md#1", "quote": quote},
                    ]
                )

                response = self.answer(model)

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), self.abstention)

    def test_quote_from_a_different_retrieved_passage_abstains(self) -> None:
        model = Mock(return_value=[{"citation_id": "cache.md#1", "quote": self.quote}])

        response = self.answer(model, query="gateway queue cache expires", top_k=2)

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.abstention)
        _, passages = model.call_args.args
        self.assertEqual({passage.citation_id for passage in passages}, {"queue.md#1", "cache.md#1"})

    def test_out_of_domain_query_abstains_without_calling_model(self) -> None:
        model = Mock()

        response = self.answer(model, query="zebra")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.abstention)
        model.assert_not_called()

    def test_empty_model_output_abstains(self) -> None:
        response = self.answer(Mock(return_value=[]))

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), self.abstention)

    def test_malformed_or_unsolicited_candidate_fields_abstain(self) -> None:
        for candidate in (
            {"citation_id": "queue.md#1"},
            {"citation_id": "queue.md#1", "quote": 429},
            {"citation_id": "queue.md#1", "quote": self.quote, "answer": "External claim"},
        ):
            with self.subTest(candidate=candidate):
                response = self.answer(Mock(return_value=[candidate]))

                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), self.abstention)

    def test_malformed_outer_output_returns_service_unavailable(self) -> None:
        for output in (
            "the model returned prose",
            {"citation_id": "queue.md#1", "quote": self.quote},
        ):
            with self.subTest(output=output):
                response = self.answer(Mock(return_value=output))

                self.assertEqual(response.status_code, 503)

    def test_unavailable_model_does_not_leak_provider_details(self) -> None:
        model = Mock(side_effect=AnswerModelError("internal provider connection details"))

        response = self.answer(model)

        self.assertEqual(response.status_code, 503)
        self.assertNotIn("internal provider", response.text)

    def test_missing_model_configuration_returns_service_unavailable(self) -> None:
        with patch.dict("os.environ", clear=True):
            with TestClient(create_app(self.corpus)) as client:
                response = client.post("/answer", json={"query": self.question})

        self.assertEqual(response.status_code, 503)

    def test_invalid_request_returns_validation_error_without_calling_model(self) -> None:
        model = Mock()

        self.assertEqual(self.answer(model, query="  ").status_code, 422)
        self.assertEqual(self.answer(model, top_k=11).status_code, 422)
        model.assert_not_called()

    def test_local_model_adapter_uses_structured_chat_protocol(self) -> None:
        requests = []
        choice = {
            "finish_reason": "stop",
            "message": {"content": json.dumps({"selection": 1})},
        }
        provider_reply = {"choices": [choice]}

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                payload = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, payload))
                body = json.dumps(provider_reply).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format: str, *args: object) -> None:
                pass

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            worker = Thread(target=server.serve_forever, daemon=True)
            worker.start()
            try:
                model = LocalAnswerModel("test-model", port=server.server_port, timeout=3)
                response = self.answer(model)
                choice["message"]["content"] = json.dumps({"selection": 0})
                abstained = self.answer(model)
                choice["message"]["content"] = json.dumps({"selection": 999})
                unknown = self.answer(model)
                choice["message"]["content"] = json.dumps({"selection": True})
                malformed = self.answer(model)
                choice["finish_reason"] = "length"
                choice["message"]["content"] = json.dumps({"selection": 1})
                truncated = self.answer(model)
            finally:
                server.shutdown()
                worker.join()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(
            response.json()["evidence"],
            [{
                "citation_id": "queue.md#1",
                "source": "queue.md",
                "quote": "When the queue is full, the gateway returns HTTP 429.",
            }],
        )
        self.assertEqual(abstained.json(), self.abstention)
        self.assertEqual(unknown.json(), self.abstention)
        self.assertEqual(malformed.status_code, 503)
        self.assertEqual(truncated.status_code, 503)
        self.assertEqual(len(requests), 5)
        route, request = requests[0]
        self.assertEqual(route, "/v1/chat/completions")
        self.assertEqual(request["model"], "test-model")
        self.assertFalse(request["stream"])
        schema = request["response_format"]["json_schema"]["schema"]
        self.assertEqual(schema["properties"]["selection"]["maximum"], 1)
        user_data = json.loads(request["messages"][-1]["content"])
        self.assertEqual(user_data["question"], self.question)
        self.assertEqual(user_data["excerpts"]["1"], response.json()["evidence"][0]["quote"])


if __name__ == "__main__":
    unittest.main()
