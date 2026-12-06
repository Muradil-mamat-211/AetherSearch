# RL Recipe

This directory contains the default five-GPU AetherSearch RL recipe and the
published four-GPU reference recipe. SFT and DPO have independent entrypoints
under [`../../sft/`](../../sft/) and [`../../dpo/`](../../dpo/).

The entry recipe composes four independent concerns:

| Concern | Source |
|---|---|
| experiment and schedule | inherited algorithm configuration |
| external artifacts | `AETHERSEARCH_ASSET_MANIFEST` and local path variables |
| hardware mapping | `configs/hardware/5x48gb_4rl.yaml` |
| runtime mapping | `configs/runtime/verl_fsdp2_vllm_4x48_reference.yaml` |
| qualification mode | `portable` |

The default `train_5x48gb.yaml` assigns GPU 0 to the hybrid retriever and
asynchronous evaluator. GPUs 1–4 run the four FSDP2 ranks and four `TP=1` vLLM
replicas. It uses `top_p=1.0` for training rollout. RAGEN-2 prompt selection uses
a cumulative Outcome variance mass of `0.90`.

Each eligible Search or Answer turn provides one advantage to its action
tokens. The learner computes a new/old ratio for each action token and applies
DAPO Clip-Higher with `policy.clip_epsilon_low=0.20` and
`policy.clip_epsilon_high=0.28`. Update-level ratio and clip metrics use action
tokens, and turn records include the token ratio mean and signed clipping
counts. The four-GPU reference profile uses adaptive turn-level clipping.

The five-GPU recipe enables dynamic token batching in `runtime.learner` at
sequence parallel size 1. The actor update, old-policy forward, and
fixed-reference forward each use a budget of 32768 padded input tokens
per learner GPU. Each trajectory includes the prompt, sampled
actions, and retrieval observations. To tune learner capacity, override the
three budget keys in a local recipe that extends `train_5x48gb.yaml`.

The five-GPU learner uses veRL 0.6.1's Torch FusedLinearForPPO for actor, old
policy, and fixed reference action log-probs. Old scores still come from the
frozen pre-update learner actor. The reference caches detached per-action
scores on CPU. The actor uses one differentiable score per action for PPO
and veRL k3, with the existing KL coefficient and reductions. The worker runs
the fused head inside the Qwen2 FSDP2 root's forward. Backward recomputes
temporary vocabulary blocks rather than saving them across the microbatch.
To explicitly select the prior exact KL for comparison, set
policy.kl_estimator to full_vocab, policy.full_vocab_reference_kl to true,
and runtime.learner.logprob_backend to eager in a local recipe.


On GPUs 1–4, veRL synchronizes the actor weights to the colocated vLLM
replicas at the rollout boundary and sleeps those replicas for learner
computation. The fixed reference uses native FSDP2 CPU parameter offload.
The actor's AdamW moments reside on the CPU between optimizer steps and are
loaded to the actor parameter devices for the single step. The optimizer
offload and token budgets require target-GPU memory and throughput validation.

The formal runtime saves a resumable checkpoint and exports the model weights
every 10 successful updates. Evaluation runs every 20 successful updates
and uses all 1,400 rows of
[`muradil211/AetherSearch_Eval_1400`](https://huggingface.co/datasets/muradil211/AetherSearch_Eval_1400),
in original `eval_1400.jsonl` row order. The manifest locks the file SHA-256,
total row count, seven source counts, and
all row identities.

The evaluator constructs the existing Search-R1 user prompt from `question`
and keeps `answers` exclusively for scoring. Diagnostic evidence is not loaded.

Download the pinned validation JSONL from Hugging Face:

```bash
hf download muradil211/AetherSearch_Eval_1400 eval_1400.jsonl \
  --repo-type dataset --revision db4f3c87a2f1cf1d14117954d69756cb246bc2d2 \
  --local-dir /path/to/eval-data
```

Set `AETHERSEARCH_VALIDATION_DATA=/path/to/eval-data/eval_1400.jsonl` in the
local environment file. Evaluation uses greedy decoding.

Download the upstream Search-R1 training parquet; it is not duplicated in this
repository:

```bash
hf download PeterJinGo/nq_hotpotqa_train train.parquet \
  --repo-type dataset --local-dir /path/to/train-data
```

The recipe's train-data contract is the upstream file SHA-256 recorded in
`configs/base.yaml` and `EXTERNAL_ASSETS.md`.

Prepare a local environment file without committing machine paths:

```bash
cp environment/env.template.sh environment/env.local.sh
# Edit environment/env.local.sh, then:
source environment/env.local.sh
```

Resolve and validate the recipe without starting services:

```bash
bash scripts/train_rl.sh --dry-run
```

Start the default five-GPU RL run.

```bash
bash scripts/train_rl.sh
```

Resume only from a checkpoint that has passed the repository's fresh-runtime
distributed restore validation:

```bash
bash scripts/resume_rl.sh \
  --config /path/to/source_run/configs/resolved_config.yaml \
  --checkpoint /path/to/checkpoint \
  --restore-validation /path/to/restore_validation.json \
  --source-run /path/to/source_run
```

By default, the launcher creates a timestamped run below
`AETHERSEARCH_RUNTIME_ROOT`. Use `--run-dir PATH` to select an exact run
directory. The launcher materializes `configs/resolved_config.yaml` there,
runs the formal preflight, then starts the Retriever, asynchronous
training-time evaluation worker, and RL runtime from the same
resolved config.

The historical `train_4x48gb.yaml` uses GPU 0 for retrieval/evaluation, GPUs
1–3 for RL, and `top_p=0.95` for rollout. Select it explicitly to reproduce the
`official_4x48gb_v1` reference profile.

```bash
bash scripts/train_rl.sh --config recipes/rl/train_4x48gb.yaml
```

A different server uses a user-owned hardware/runtime YAML and
`qualification.mode: portable`; algorithm Python code is unchanged. Generic
non-reference layouts are covered only by CPU configuration-planning tests.
That synthetic coverage does not establish GPU-memory fit, runtime
compatibility, training stability, throughput, or production qualification.
