"""Audit-aware client for the shared AetherSearch RRF service."""

from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import signal
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator
from urllib.parse import urlsplit

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from agentic_rl.retriever.health import query_health
from agentic_rl.retriever.policy import expected_retriever_health, load_retriever_policy


POLICY = load_retriever_policy()
SERVICE_URL = POLICY["service_url"]
RETRIEVE_URL = SERVICE_URL.rstrip("/") + POLICY["retrieve_endpoint"]
RETRIEVAL_DEADLINE_SECONDS = 120
MAX_BATCH_QUERIES = 8


def retriever_asset_path(key: str) -> Path:
    value = str(POLICY[key]).replace(
        "${AETHERSEARCH_PROJECT_ROOT}",
        os.environ.get("AETHERSEARCH_PROJECT_ROOT", str(PROJECT_ROOT)),
    )
    return Path(os.path.expandvars(value)).expanduser().resolve()


def retriever_command_matches(argv: list[str], cwd: Path) -> bool:
    if not any((cwd / arg).resolve() == retriever_asset_path("server_source") for arg in argv[1:] if arg):
        return False
    parser = argparse.ArgumentParser(add_help=False, exit_on_error=False)
    asset_flags = {
        "bm25_index_path": "bm25_index_path",
        "dense_index_path": "dense_index_path",
        "corpus_path": "corpus_path",
        "retriever_model": "dense_encoder_path",
    }
    for flag in asset_flags:
        parser.add_argument("--" + flag.replace("_", "-"))
    parser.add_argument("--retriever-name", default="e5")
    parser.add_argument("--faiss-gpu", action="store_true")
    parser.add_argument("--port", type=int, default=8000)
    try:
        args, _ = parser.parse_known_args(argv[1:])
    except (argparse.ArgumentError, ValueError):
        return False
    return (
        args.faiss_gpu
        and args.retriever_name == POLICY["dense_encoder_name"]
        and args.port == urlsplit(SERVICE_URL).port
        and all(
            getattr(args, flag) and (cwd / getattr(args, flag)).resolve() == retriever_asset_path(key)
            for flag, key in asset_flags.items()
        )
    )


def retriever_process_verified() -> bool:
    """Verify the local process serving this port and its loaded RRF policy."""
    port = f"{urlsplit(SERVICE_URL).port:04X}"
    inodes = set()
    for table in ("tcp", "tcp6"):
        try:
            for line in Path("/proc/net", table).read_text().splitlines()[1:]:
                fields = line.split()
                if fields[3] == "0A" and fields[1].rsplit(":", 1)[1] == port:
                    inodes.add(f"socket:[{fields[9]}]")
        except (OSError, IndexError):
            continue
    if not inodes:
        return False
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            if not any(os.readlink(fd) in inodes for fd in (proc / "fd").iterdir()):
                continue
            argv = (proc / "cmdline").read_bytes().decode("utf-8", "replace").split("\0")
            if retriever_command_matches(argv, (proc / "cwd").resolve()):
                query_health(SERVICE_URL, timeout_seconds=5)
                return True
        except (OSError, RuntimeError, ValueError):
            continue
    return False


def retrieval_run_settings() -> dict[str, Any]:
    return {"url": SERVICE_URL, "mode": POLICY["mode"], **expected_retriever_health()}


@contextlib.contextmanager
def retrieval_deadline(seconds: float = RETRIEVAL_DEADLINE_SECONDS) -> Iterator[None]:
    """Bound the complete synchronous retrieval, including a slow HTTP body."""
    if threading.current_thread() is not threading.main_thread() or signal.getitimer(signal.ITIMER_REAL) != (0.0, 0.0):
        raise RuntimeError("retrieval_deadline_requires_main_thread_without_existing_timer")
    previous = signal.getsignal(signal.SIGALRM)

    def expired(signum: int, frame: Any) -> None:
        raise TimeoutError("retrieval_deadline_exceeded")

    signal.signal(signal.SIGALRM, expired)
    try:
        signal.setitimer(signal.ITIMER_REAL, seconds)
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


@dataclass
class RetrievedDoc:
    doc_id: str
    title: str
    text: str
    source_branch: str
    bm25_rank: int | None
    dense_rank: int | None
    rrf_score: float


def _audited_document(item: dict[str, Any]) -> RetrievedDoc:
    doc = item["document"]
    doc_id = doc["id"]
    title = doc["title"].strip()
    text = " ".join(doc["text"].split())
    if not isinstance(doc_id, str) or not doc_id or not title or not text:
        raise ValueError("invalid_wiki18_passage")
    ranks = [
        (branch, doc.get(f"{branch}_rank"))
        for branch in ("bm25", "dense")
        if doc.get(f"{branch}_rank") is not None
    ]
    if not ranks or any(
        type(rank) is not int or not 1 <= rank <= POLICY[f"{branch}_top_n"]
        for branch, rank in ranks
    ):
        raise ValueError("invalid_retrieval_ranks")
    score = float(item["score"])
    if not math.isclose(score, sum(1 / (POLICY["rrf_k"] + rank) for _, rank in ranks), rel_tol=1e-9):
        raise ValueError("rrf_score_invalid")
    return RetrievedDoc(
        doc_id=doc_id,
        title=title,
        text=text,
        source_branch="both" if len(ranks) == 2 else ranks[0][0],
        bm25_rank=doc.get("bm25_rank"),
        dense_rank=doc.get("dense_rank"),
        rrf_score=score,
    )


class VerifiedHybridRetriever:
    """Use the shared retriever and retain the ranks needed by teacher audits."""

    def __init__(self) -> None:
        self.session = requests.Session()
        self.session.trust_env = False
        self.trace: list[dict[str, Any]] = []

    def retrieve(self, query: str, topk: int) -> list[RetrievedDoc]:
        return self.retrieve_batch([query], topk)[0]

    def retrieve_batch(self, queries: list[str], topk: int) -> list[list[RetrievedDoc]]:
        if topk != POLICY["top_k"]:
            raise ValueError(f"restricted_retriever_topk_must_be_{POLICY['top_k']}")
        if not 1 <= len(queries) <= MAX_BATCH_QUERIES:
            raise ValueError("restricted_retriever_batch_invalid")
        if any(not isinstance(query, str) or not query.strip() or len(query) > 300 for query in queries):
            raise ValueError("invalid_search_query")

        started = time.perf_counter()
        with retrieval_deadline():
            rows = self._request(queries, topk)
            if not isinstance(rows, list) or len(rows) != len(queries):
                raise RuntimeError("hybrid_batch_result_count_invalid")
            batches = []
            for row in rows:
                if not isinstance(row, list) or len(row) != topk:
                    raise RuntimeError("hybrid_candidate_count_invalid")
                docs = [_audited_document(item) for item in row]
                if len({doc.doc_id for doc in docs}) != topk:
                    raise RuntimeError("hybrid_candidate_identity_invalid")
                batches.append(docs)

        elapsed = time.perf_counter() - started
        for query, docs in zip(queries, batches, strict=True):
            self.trace.append({
                "query": query,
                "documents": docs_to_jsonable(docs),
                "information": format_information(docs),
                "seconds": elapsed,
            })
        return batches

    def _request(self, queries: list[str], topk: int) -> Any:
        payload = {"queries": queries, "topk": topk, "return_scores": True, "mode": "hybrid"}
        limit = 2_097_152 * len(queries)
        with self.session.post(
            RETRIEVE_URL,
            params={"include_ranks": "true"},
            json=payload,
            timeout=RETRIEVAL_DEADLINE_SECONDS,
            allow_redirects=False,
            stream=True,
            headers={"Accept": "application/json", "Accept-Encoding": "identity"},
        ) as response:
            if response.status_code != 200:
                raise RuntimeError(f"restricted_retriever_http_{response.status_code}")
            if (
                response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json"
                or response.headers.get("Content-Encoding", "identity").lower() != "identity"
            ):
                raise RuntimeError("restricted_retriever_response_type_invalid")
            length = response.headers.get("Content-Length")
            if length is not None and (not length.isdecimal() or int(length) > limit):
                raise RuntimeError("restricted_retriever_response_size_invalid")
            body = bytearray()
            for chunk in response.iter_content(chunk_size=16384):
                body.extend(chunk)
                if len(body) > limit:
                    raise RuntimeError("restricted_retriever_response_too_large")
        try:
            return json.loads(body)["result"]
        except (ValueError, TypeError, KeyError) as exc:
            raise RuntimeError("restricted_retriever_invalid_json") from exc

    def close(self) -> None:
        self.session.close()


def format_information(docs: list[RetrievedDoc]) -> str:
    lines = ["<information>"]
    for i, doc in enumerate(docs, 1):
        title = doc.title.replace('"', "'")
        lines.append(f'Doc {i}(Title: "{title}") {doc.text}')
    lines.append("</information>")
    return "\n".join(lines)


def docs_to_jsonable(docs: list[RetrievedDoc]) -> list[dict[str, Any]]:
    return [
        {
            "doc_id": doc.doc_id,
            "title": doc.title,
            "text": doc.text,
            "source_branch": doc.source_branch,
            "bm25_rank": doc.bm25_rank,
            "dense_rank": doc.dense_rank,
            "rrf_score": doc.rrf_score,
        }
        for doc in docs
    ]
