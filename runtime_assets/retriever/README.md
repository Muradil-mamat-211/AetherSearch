# Retriever Runtime Asset

The retrieval service is shared by SFT teacher data generation, DPO preference
generation, RL rollout, and evaluation. Pyserini/Lucene BM25 and E5/FAISS
each retrieve up to 20 passages for the same query. Reciprocal Rank Fusion
uses one-based ranks and `k=60`, and returns the top three passages.

| File | Purpose |
|---|---|
| `hybrid_retrieval_server.py` | hybrid sparse/dense retrieval server |
| `retriever_rrf_v1.yaml` | release snapshot of the RRF service settings |
| `retriever.yaml` | original immutable release snapshot for historical checkpoints |

Model, corpus, and index artifacts are external inputs configured through
`environment/env.local.sh` and the asset manifest. GPU placement is derived
from the resolved topology rather than fixed in this directory.
Pinned upstream revisions, download and assembly commands, expected sizes, and
checksums are documented in `../../EXTERNAL_ASSETS.md`. Those assets remain in
their upstream repositories and are not copied into this GitHub repository.

The active retrieval policy comes from
[`configs/retriever_external.yaml`](../../configs/retriever_external.yaml).
`scripts/launch_retriever.sh` reads the composed recipe with `load_config()`
and passes these settings as CLI arguments. The server's CLI defaults read the
same policy. The composed `runtime.retriever` profile supplies batching,
timeouts, and GPU settings. The release snapshots supply checkpoint and asset
manifest checksums.

Start the service for data generation from a terminal with the project's
environment configured.

```bash
bash scripts/launch_retriever.sh --retriever-only recipes/rl/train_5x48gb.yaml
```

This resolves the same retriever policy and backend settings before the RL
checkpoints and training datasets are available. Set the visible GPU for
standalone data generation in the process environment.

`POST /retrieve` accepts the existing request shape. Hybrid requests use
`topk=3` and return RRF scores when `return_scores=true`. Sparse and dense
diagnostic modes return their native scores. SFT audits opt in to per-document
rank provenance using `/retrieve?include_ranks=true`. `GET /health` reports
the loaded RRF settings and the FAISS index identity.

The shared GPU profile loads the E5 encoder in FP16 and stores FAISS index
vectors in FP16 on the GPU. SFT, DPO, and RL check for `encoder_dtype=float16`
and `faiss_gpu_use_fp16=true` on `/health` before using the service.
