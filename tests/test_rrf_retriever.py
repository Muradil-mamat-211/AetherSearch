from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from agentic_rl.assets import sha256_file
from agentic_rl.config import ConfigError, load_retriever_launch_config
from agentic_rl.retriever.health import RetrieverHealth
from agentic_rl.retriever.policy import expected_retriever_health, load_retriever_policy
from agentic_rl.runtime.retriever_command import build_retriever_command


ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def server():
    for module in ("faiss", "datasets", "torch", "transformers", "fastapi", "uvicorn", "httpx"):
        pytest.importorskip(module)
    path = ROOT / "runtime_assets/retriever/hybrid_retrieval_server.py"
    spec = importlib.util.spec_from_file_location("aethersearch_rrf_server", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def candidates(ids):
    return [{"id": docid} for docid in ids], [1.0] * len(ids)


def fuse(server, bm25, dense):
    retriever = server.HybridRetriever.__new__(server.HybridRetriever)
    retriever.rrf_k = 60.0
    docs, scores = retriever._fuse_one(candidates(dense), candidates(bm25), 3, "hybrid")
    return {doc["id"]: score for doc, score in zip(docs, scores, strict=True)}


def test_rank_one_in_both_retrievers_is_merged(server):
    assert fuse(server, [1], ["1"]) == {"1": pytest.approx(2 / 61)}


def test_different_ranks_and_single_branch_contributions(server):
    result = fuse(server, ["sparse", "shared"], ["dense", "other", "shared"])
    assert result == {
        "shared": pytest.approx(1 / 62 + 1 / 63),
        "sparse": pytest.approx(1 / 61),
        "dense": pytest.approx(1 / 61),
    }


def test_duplicate_within_branch_uses_its_first_rank(server):
    assert fuse(server, ["1", "1"], ["1"]) == {"1": pytest.approx(2 / 61)}


def test_top_three_of_forty_and_stable_ties(server):
    result = fuse(server, [f"b{i}" for i in range(20)], [f"d{i}" for i in range(20)])
    assert list(result) == ["b0", "d0", "b1"]
    assert result["b1"] == pytest.approx(1 / 62)


@pytest.mark.parametrize(
    ("bm25", "dense", "expected"),
    [([], [], {}), (["a"], [], {"a": 1 / 61}), ([], ["a"], {"a": 1 / 61})],
)
def test_empty_branches(server, bm25, dense, expected):
    assert fuse(server, bm25, dense) == pytest.approx(expected)


@pytest.fixture
def backend(server, monkeypatch, tmp_path):
    corpus = [{"id": str(i), "contents": f'"Title {i}"\nPassage {i}.'} for i in (1, 2, 3)]
    index = server.faiss.IndexFlatIP(2)
    index.add(server.np.array([[1, 0], [0, 1], [0.5, 0.5]], dtype="float32"))
    queries = []

    class LuceneSearcher:
        def __init__(self, _path):
            pass

        def search(self, query, topn):
            assert topn == 20
            queries.append(query)
            return [SimpleNamespace(docid=str(i), score=score) for i, score in ((1, 4), (2, 2))]

        def doc(self, docid):
            return SimpleNamespace(raw=lambda: json.dumps(corpus[int(docid) - 1]))

    lucene = ModuleType("pyserini.search.lucene")
    lucene.LuceneSearcher = LuceneSearcher
    monkeypatch.setitem(sys.modules, lucene.__name__, lucene)
    monkeypatch.setattr(server.datasets, "load_dataset", lambda *args, **kwargs: corpus)
    monkeypatch.setattr(server.faiss, "read_index", lambda _path: index)
    monkeypatch.setattr(
        server, "DenseEncoder",
        lambda **kwargs: SimpleNamespace(
            dtype="float32",
            encode=lambda batch: server.np.tile(
                server.np.array([[1, 0]], dtype="float32"), (len(batch), 1)
            )
        ),
    )
    retriever = server.HybridRetriever(SimpleNamespace(
        topk=3, rrf_k=60.0, bm25_topn=20, dense_topn=20,
        dense_query_batch_size=2, bm25_workers=2, request_batch_max_queries=8,
        request_batch_wait_ms=1, request_wait_timeout_seconds=2,
        corpus_path=tmp_path / "corpus", bm25_index_path=tmp_path / "bm25",
        dense_index_path=tmp_path / "index", retriever_model=tmp_path / "encoder",
        faiss_gpu=False, require_faiss_gpu=False, dense_device="cpu",
        retriever_name="e5", query_max_length=256, retrieval_use_fp16=False,
    ))
    monkeypatch.setattr(server, "retriever", retriever)
    yield retriever, queries
    retriever.close()


def test_faiss_padding_ids_do_not_enter_corpus(backend):
    retriever, _ = backend
    docs, scores = retriever._dense_search_many(["same query"])[0]
    assert [doc["id"] for doc in docs] == ["1", "3", "2"]
    assert scores == [1.0, 0.5, 0.0]
    with pytest.raises(IndexError, match="Invalid FAISS"):
        retriever._doc_from_corpus_idx(-1)


def test_cuda_encoder_converts_model_weights_to_fp16(server, monkeypatch):
    model = server.torch.nn.Linear(2, 2)
    devices = []
    monkeypatch.setattr(model, "to", devices.append)
    monkeypatch.setattr(server.AutoModel, "from_pretrained", lambda *_args, **_kwargs: model)
    monkeypatch.setattr(server.AutoTokenizer, "from_pretrained", lambda *_args, **_kwargs: None)

    encoder = server.DenseEncoder("e5", "encoder", "cuda", use_fp16=True)

    assert devices == [server.torch.device("cuda")]
    assert encoder.dtype == "float16"
    assert all(weight.dtype == server.torch.float16 for weight in model.parameters())


def test_streamed_faiss_index_receives_fp16_config(server, backend, monkeypatch):
    retriever, _ = backend
    gpu_configs = []

    def make_gpu_index(_resources, dimension, config):
        gpu_configs.append(config)
        return server.faiss.IndexFlatIP(dimension)

    monkeypatch.setattr(server.faiss, "StandardGpuResources", object, raising=False)
    monkeypatch.setattr(server.faiss, "GpuIndexFlatConfig", SimpleNamespace, raising=False)
    monkeypatch.setattr(server.faiss, "GpuIndexFlatIP", make_gpu_index, raising=False)
    index = retriever._stream_flat_index_to_gpu(SimpleNamespace(
        faiss_gpu_device=0, faiss_gpu_use_fp16=True,
        faiss_temp_memory_mb=256, faiss_add_batch_size=0,
    ))

    assert len(gpu_configs) == 1
    assert gpu_configs[0].useFloat16 is True
    assert index.ntotal == retriever.dense_index.ntotal


def test_retrieve_api_with_and_without_provenance(server, backend):
    from fastapi.testclient import TestClient

    _, queries = backend
    with TestClient(server.app) as client:
        request = {"queries": ["Full Original Query"], "topk": 3, "return_scores": True}
        response = client.post("/retrieve", json=request)
        response.raise_for_status()
        first = response.json()["result"][0][0]
        assert set(first) == {"document", "score"}
        assert set(first["document"]) == {"id", "title", "text", "contents"}
        assert first["score"] == pytest.approx(2 / 61)
        plain = client.post("/retrieve", json={**request, "return_scores": False})
        assert plain.json()["result"][0][0] == first["document"]
        audit = client.post("/retrieve?include_ranks=true", json=request).json()["result"][0][0]
        assert audit["document"]["bm25_rank"] == audit["document"]["dense_rank"] == 1
        assert audit["score"] == first["score"]
        assert client.post("/retrieve", json={**request, "topk": 2}).status_code == 422
        assert client.post("/retrieve", json={**request, "queries": []}).json() == {"result": []}
        health = client.get("/health").json()
        assert all(health[key] == value for key, value in expected_retriever_health().items())
        assert health["encoder_dtype"] == "float32"
        assert health["faiss_gpu_use_fp16"] is False
    assert queries == ["Full Original Query"] * 3


@pytest.mark.parametrize(("mode", "score"), [("dense", 1.0), ("sparse", 4.0)])
def test_single_branch_api_uses_native_scores(server, backend, mode, score):
    from fastapi.testclient import TestClient

    with TestClient(server.app) as client:
        response = client.post(
            "/retrieve", json={"queries": ["query"], "mode": mode, "topk": 1, "return_scores": True}
        )
        response.raise_for_status()
        assert response.json()["result"][0][0]["score"] == score


def test_cli_uses_canonical_settings(server, monkeypatch, tmp_path):
    started = []
    monkeypatch.setattr(server, "HybridRetriever", lambda args: started.append(args))
    monkeypatch.setattr(server.uvicorn, "run", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(server, "setup_logging", lambda _path: None)
    argv = [
        "server", "--bm25-index-path", "bm25", "--dense-index-path", "dense",
        "--corpus-path", "corpus", "--retriever-model", "e5", "--log-file", str(tmp_path / "log"),
    ]
    monkeypatch.setattr(sys, "argv", argv)
    server.main()
    args = started[0]
    assert (args.bm25_topn, args.dense_topn, args.rrf_k, args.topk) == (20, 20, 60.0, 3)
    monkeypatch.setattr(sys, "argv", [*argv, "--rrf-k", "61"])
    with pytest.raises(SystemExit) as error:
        server.main()
    assert error.value.code == 2


def test_release_snapshot_and_manifest_match_canonical_policy():
    import yaml

    policy = load_retriever_policy()
    manifest = yaml.safe_load((ROOT / "configs/assets/aethersearch_release_v1.yaml").read_text())
    declared = manifest["assets"]["retriever_config"]
    assert declared["path"] == policy["server_config_source"]
    snapshot = ROOT / declared["path"].removeprefix("${AETHERSEARCH_PROJECT_ROOT}/")
    assert sha256_file(snapshot) == declared["sha256"]
    assert yaml.safe_load(snapshot.read_text())["retrieval"] == {
        key: policy[key] for key in ("top_k", "bm25_top_n", "dense_top_n", "fusion_method", "rrf_k",
                                     "corpus_path", "bm25_index_path", "dense_index_path")
    } | {"query_encoder": policy["dense_encoder_path"], "query_encoder_name": "e5", "query_max_length": 256}


@pytest.mark.parametrize(("key", "invalid_value"), [
    ("rrf_k", 61.0), ("encoder_dtype", "float32"), ("faiss_gpu_use_fp16", False),
])
def test_getting_ready_requires_rrf_and_fp16(key, invalid_value):
    settings = {**expected_retriever_health(), "encoder_dtype": "float16", "faiss_gpu_use_fp16": True}
    health = RetrieverHealth(True, True, "GpuIndexFlatIP", 4, 4, 768, settings)
    health.assert_expected()
    health.raw[key] = invalid_value
    with pytest.raises(RuntimeError, match=key):
        health.assert_expected()


def test_data_generation_uses_same_recipe_without_rl_assets(tmp_path, monkeypatch):
    monkeypatch.delenv("AETHERSEARCH_ACTOR_MODEL", raising=False)
    monkeypatch.delenv("AETHERSEARCH_TRAIN_DATA", raising=False)
    monkeypatch.setenv("AETHERSEARCH_PROJECT_ROOT", str(ROOT))
    monkeypatch.setenv("AETHERSEARCH_RUNTIME_ROOT", str(tmp_path / "runs"))
    monkeypatch.setenv("AETHERSEARCH_RETRIEVER_PYTHON", sys.executable)
    for key in ("CORPUS_PATH", "BM25_INDEX_PATH", "DENSE_INDEX_PATH", "DENSE_ENCODER_PATH"):
        file = tmp_path / key
        file.touch()
        monkeypatch.setenv(f"AETHERSEARCH_{key}", str(file))

    recipe = ROOT / "recipes/rl/train_5x48gb.yaml"
    config = load_retriever_launch_config(recipe)
    command = build_retriever_command(config)
    assert {flag: command[command.index(flag) + 1] for flag in (
        "--topk", "--bm25-topn", "--dense-topn", "--rrf-k"
    )} == {"--topk": "3", "--bm25-topn": "20", "--dense-topn": "20", "--rrf-k": "60.0"}
    assert {"--retrieval-use-fp16", "--faiss-gpu-use-fp16", "--require-faiss-gpu"}.issubset(command)
    assert command[command.index("--dense-device") + 1] == "cuda"

    override = tmp_path / "wrong.yaml"
    override.write_text(f"extends: {recipe}\nretriever:\n  rrf_k: 61\n")
    with pytest.raises(ConfigError, match="retriever.rrf_k must be 60"):
        load_retriever_launch_config(override)
