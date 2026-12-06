"""Offline batching and global-budget tests; no retriever service or API calls."""

import io
import sys
import unittest
from unittest.mock import patch
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "search_sft_hybrid_v1"))

from batched_retriever import BatchedRetrieverCoordinator
from deepseek_client import APIError, DeepSeekClient, SharedRequestBudget
from hybrid_retriever_v1 import VerifiedHybridRetriever
from test_deepseek_rollout import FixtureRetriever, KEY


class RecordingBackend:
    def __init__(self):
        self.calls = []
        self.fixture = FixtureRetriever()
        self.trace = []

    def retrieve(self, query, topk):
        self.calls.append([query])
        return self.fixture.retrieve(query, topk)

    def retrieve_batch(self, queries, topk):
        self.calls.append(list(queries))
        self.trace.extend({"query": query} for query in queries)
        return [self.fixture.retrieve(query, topk) for query in queries]


class BatchedRetrieverTests(unittest.TestCase):
    def test_independent_queries_share_one_backend_batch(self):
        backend = RecordingBackend()
        coordinator = BatchedRetrieverCoordinator(backend, max_batch_queries=2, batch_wait_ms=5)
        first = coordinator.submit("first", 3)
        second = coordinator.submit("second", 3)
        self.assertEqual(coordinator.dispatch(), 2)
        self.assertEqual(backend.calls, [["first", "second"]])
        self.assertEqual(backend.trace, [])
        self.assertEqual(first.result()[1].doc_id, "2")
        self.assertEqual(second.result()[1].doc_id, "2")
        self.assertEqual(coordinator.max_observed_batch, 2)

    def test_backend_failure_unblocks_every_waiter(self):
        class FailingBackend(RecordingBackend):
            def retrieve_batch(self, queries, topk):
                raise RuntimeError("backend_unavailable")

        coordinator = BatchedRetrieverCoordinator(FailingBackend(), max_batch_queries=2)
        futures = [coordinator.submit(query, 3) for query in ("first", "second")]
        coordinator.dispatch()
        for future in futures:
            with self.assertRaisesRegex(RuntimeError, "backend_unavailable"):
                future.result()

    def test_cancellation_unblocks_pending_request(self):
        coordinator = BatchedRetrieverCoordinator(RecordingBackend())
        future = coordinator.submit("first", 3)
        coordinator.fail_pending()
        with self.assertRaisesRegex(RuntimeError, "retrieval_cancelled"):
            future.result()

    def test_global_budget_is_atomic_across_workers(self):
        budget = SharedRequestBudget(3)

        def attempt(_):
            try:
                budget.reserve()
                return True
            except APIError:
                return False

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(attempt, range(20)))
        self.assertEqual(sum(results), 3)
        self.assertEqual(budget.count, 3)

    def test_real_client_transport_charges_shared_budget_before_http(self):
        budget = SharedRequestBudget(1)
        client = DeepSeekClient("deepseek-flash", KEY, retries=0, request_budget=budget)
        calls = []

        def open_request(*_args, **_kwargs):
            calls.append(True)
            return io.BytesIO(b"{}")

        client.opener = SimpleNamespace(open=open_request)
        self.assertEqual(client._post({}), ({}, 1))
        with self.assertRaisesRegex(APIError, "api_request_budget_exhausted"):
            client._post({})
        self.assertEqual(len(calls), 1)
        self.assertEqual(budget.count, 1)

    def test_batched_rrf_matches_individual_retrieval(self):
        backend = VerifiedHybridRetriever()
        self.addCleanup(backend.close)

        def fetch(queries, topk):
            return [
                [
                    {"document": {"id": f"{query}:{rank}", "title": query,
                                  "text": "wiki18 passage", "bm25_rank": rank},
                     "score": 1 / (60 + rank)}
                    for rank in range(1, topk + 1)
                ]
                for query in queries
            ]

        with patch.object(backend, "_request", side_effect=fetch) as request:
            queries = ["alpha", "beta"]
            batched = backend.retrieve_batch(queries, 3)
            request.assert_called_once_with(queries, 3)
            self.assertEqual(batched, [backend.retrieve(query, 3) for query in queries])


if __name__ == "__main__":
    unittest.main()
