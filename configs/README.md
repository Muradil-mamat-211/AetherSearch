# Configuration System

The default public entry configuration is `recipes/rl/train_5x48gb.yaml`. It
composes the training experiment, external assets, physical topology, and
runtime mapping. Machine-local paths come from `environment/env.local.sh`.

These are RL configurations. The independent SFT and DPO DeepSpeed files live
at [`sft/configs/ds_zero3_bf16.json`](../sft/configs/ds_zero3_bf16.json) and
[`dpo/configs/ds_zero3_bf16.json`](../dpo/configs/ds_zero3_bf16.json), with
their launchers under [`sft/scripts/`](../sft/scripts/) and
[`dpo/scripts/`](../dpo/scripts/). Those files fix optimization semantics but
contain no GPU count, GPU ID, node, host, or filesystem path. Each launcher
resolves local worker count and machine-local paths from its environment inside
a documented single-node `torchrun` boundary.

The public prompt filter ranks candidate prompts by raw terminal-outcome sample
variance and retains the shortest prefix carrying the configured cumulative
variance mass. Retrieval scoring and Search credit are applied only after that
filtering step.

The five-GPU entry recipe selects `policy.ratio_level: token` and
`policy.clipping_mode: dapo_clip_higher_token_level`. Its
`clip_epsilon_low: 0.20` and `clip_epsilon_high: 0.28` map to veRL's actor
clip settings. The strict learner applies those bounds per valid action
token with its turn's advantage. The base and four-GPU reference profiles
use `a2tgpo_adaptive_turn_level`.

## Configuration Layers

| Layer | Responsibility |
|---|---|
| experiment | algorithm and training schedule |
| assets | model, dataset, tokenizer, corpus, and index identities |
| hardware | physical GPUs, nodes, CPU/RAM, and role placement |
| runtime | Ray/backend capacity, process environments, and server tuning |
| qualification | exact contract for the verified reference run |

`base.yaml` and inherited experiment YAML files are abstract layers. They do
not select a GPU count, CUDA mapping, Ray capacity, rollout replica layout,
GPU-memory limit, or learner micro-batch capacity. Those values come from an
explicit hardware/runtime profile. The default hardware profile is
`configs/hardware/5x48gb_4rl.yaml`. It shares the runtime capacity settings in
`configs/runtime/verl_fsdp2_vllm_4x48_reference.yaml` with the four-GPU reference
recipe.

The active runtime profile also owns every project-created Ray actor CPU
reservation. `ControlActorResourcePlan` is the shared interpretation used by
configuration validation and actor construction; the old
`controller_cpu_workers` value is only a derived resolved-config compatibility
field. Retriever batching, request waiting, FAISS options, and thread policy
likewise come from `runtime.retriever` / `runtime.environment`, not the
behavioral retriever layer or shell launchers.

`retriever_external.yaml` supplies the common behavioral retriever policy
for SFT and DPO generation, RL, and evaluation. The hybrid service uses
BM25 Top 20, E5/FAISS Top 20, RRF `k=60`, and final Top 3.
`runtime_assets/retriever/retriever_rrf_v1.yaml` is the checksummed release
snapshot for this policy.

## Topology Resolution

The hardware profile supplies one topology input. `TopologyPlan` then derives:

- visible CUDA device mappings;
- learner world size;
- Ray placement bundles;
- rollout data/tensor parallel compatibility fields;
- veRL `nnodes` and `n_gpus_per_node`.

Derived compatibility fields are materialized into the resolved configuration;
they are not independent topology sources. Backend-specific validation reports
unsupported parallel layouts separately from algorithm validation.

## Qualified and Portable Modes

The default portable configuration uses five 48 GiB GPUs, with one GPU assigned
to retrieval/asynchronous evaluation and four GPUs assigned to the RL runtime.
`configs/qualification/official_4x48gb_v1.yaml` specifies the verified four-GPU
reference settings for the explicit `train_4x48gb.yaml` recipe.

Portable mode validates generic resource minimums and topology invariants.
CPU-only synthetic layouts test configuration derivation, not GPU-memory fit,
runtime stability, throughput, convergence, or production qualification.

## Assets and Audit Inputs

`configs/assets/` records external paths and SHA-256 identities independently
from the training experiment. Replacing a model or dataset therefore requires
a new asset manifest rather than a copy of the algorithm configuration.

Retrieval-scoring audit artifacts are selected through
`AETHERSEARCH_EXACT_IG_AUDIT_ROOT`. They are executable preflight inputs, not
embedded server paths or design documents.

Other root YAML files preserve inherited experiment, retriever, schedule,
capacity, and historical compatibility layers. Public launches should resolve
the recipe rather than invoke those layers directly. Runtime values are nested
under `runtime.*` in the runtime profile and are projected into legacy
top-level fields only for compatibility with existing adapters and snapshots;
new runtime code reads the nested owner.
The legacy fallback is disabled unless a historical composition explicitly
sets `compatibility.allow_legacy_runtime_fields: true`; active profiles fail
closed when an operational runtime field is absent. Historical compatibility
files may therefore retain combined hardware/runtime values without becoming
portable entrypoints.

## Repository classification

- `recipes/rl/train_5x48gb.yaml` and its layered includes define the default
  runtime contract, including rollout `top_p=1.0`.
- `configs/qualification/` is the exact 4x48 GiB reference qualification.
- `tests/fixtures/` contains portable or compatibility test compositions.
- Root `configs/*5x48gb*`, formal resume snapshots, and related historical
  files preserve reproduction facts; they are not portable entrypoints.
- `third_party/` and vendored examples retain upstream ownership.

Historical GPU counts and paths in those snapshots are intentional evidence,
not active runtime policy.
