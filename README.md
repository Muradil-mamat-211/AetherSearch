<div align="center">

<img src="assets/aethersearch-mark.svg" alt="AetherSearch monogram" width="130">

# AetherSearch

**✨ A 3B multi-turn search agent trained with full-trajectory SFT, DPO, and information-gain-guided Agentic RL.**

[![Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-AetherSearch-yellow)](https://huggingface.co/muradil211/AetherSearch)
[![SFT Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-AetherSearch%20SFT-yellow)](https://huggingface.co/muradil211/AetherSearch_SFT)
[![SFT Data](https://img.shields.io/badge/%F0%9F%A4%97%20Data-AetherSearch%20SFT-yellow)](https://huggingface.co/datasets/muradil211/AetherSearch_SFT)
[![DPO Model](https://img.shields.io/badge/%F0%9F%A4%97%20Model-AetherSearch%20DPO-yellow)](https://huggingface.co/muradil211/AetherSearch_DPO)
[![DPO Data](https://img.shields.io/badge/%F0%9F%A4%97%20Data-AetherSearch%20DPO-yellow)](https://huggingface.co/datasets/muradil211/AetherSearch_DPO)
[![Eval Data](https://img.shields.io/badge/%F0%9F%A4%97%20Eval-Search--R1%20Full-yellow)](https://huggingface.co/datasets/muradil211/AetherSearch-Eval)
[![Code](https://img.shields.io/badge/GitHub-Code-181717?logo=github)](https://github.com/Muradil-mamat-211/AetherSearch)
[![Python](https://img.shields.io/badge/Python-3.10%2B-blue?logo=python&logoColor=white)](pyproject.toml)

🤗 [AetherSearch Model](https://huggingface.co/muradil211/AetherSearch) |
🤗 [AetherSearch SFT Model](https://huggingface.co/muradil211/AetherSearch_SFT) |
🤗 [AetherSearch SFT Data](https://huggingface.co/datasets/muradil211/AetherSearch_SFT) |
🤗 [AetherSearch DPO Model](https://huggingface.co/muradil211/AetherSearch_DPO) |
🤗 [AetherSearch DPO Data](https://huggingface.co/datasets/muradil211/AetherSearch_DPO) |
🤗 [Full Eval Data](https://huggingface.co/datasets/muradil211/AetherSearch-Eval)

</div>

## Open Resources

🔗 Models, datasets, and reproducibility inputs are linked directly below.

| Resource | Link | Contents |
|---|---|---|
| 🤗 Final model | [muradil211/AetherSearch](https://huggingface.co/muradil211/AetherSearch) | final model weights, tokenizer, config, and model card |
| 🤗 SFT-2600 data | [muradil211/AetherSearch_SFT](https://huggingface.co/datasets/muradil211/AetherSearch_SFT) | 2,600 full trajectories, provenance manifest, checksums, and dataset card |
| 🤗 DPO model repository | [muradil211/AetherSearch_DPO](https://huggingface.co/muradil211/AetherSearch_DPO) | checkpoint trained from AetherSearch SFT on the canonical 2,126-pair preference dataset |
| 🤗 DPO data | [muradil211/AetherSearch_DPO](https://huggingface.co/datasets/muradil211/AetherSearch_DPO) | train-only preference pairs, release manifest, attribution, and checksums |
| 🤗 Search-R1 train data | [PeterJinGo/nq_hotpotqa_train](https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train) | upstream `train.parquet`, pinned by checksum in `EXTERNAL_ASSETS.md` |
| 🤗 Full eval data | [muradil211/AetherSearch-Eval](https://huggingface.co/datasets/muradil211/AetherSearch-Eval) | complete 51,713-row Search-R1 `test.parquet`, provenance, and checksums |
| 🤗 RL training-time eval data | [muradil211/AetherSearch_Eval_1400](https://huggingface.co/datasets/muradil211/AetherSearch_Eval_1400) | frozen 1,400-question validation set used every 20 successful RL updates |
| Retriever assets | [`EXTERNAL_ASSETS.md`](EXTERNAL_ASSETS.md#retriever-assets) | pinned upstream corpus, BM25, FAISS, and E5 revisions with checksums and download commands |
| Code | this repository | strict SFT and DPO trainers and launchers, RL training code, configs, runtime assets, and tests |

## Table of Contents

- [Overview](#overview)
- [Highlights](#highlights)
- [Evaluation Results](#evaluation-results)
- [Quick Start](#quick-start)
- [Training Pipeline](#training-pipeline)
- [Method Overview](#method-overview)
- [Agentic RL Method](#agentic-rl-method)
- [Over-Search Improvement](#over-search-improvement)
- [RL and DPO Alternating Training](#rl-and-dpo-alternating-training)
- [Reproducibility & Configuration](#reproducibility--configuration)
- [Repository Layout](#repository-layout)
- [Release Scope](#release-scope)
- [Acknowledgements](#acknowledgements)
- [References](#references)
- [License](#license)

## Overview

AetherSearch is a 3B multi-turn search agent that operates against an external
retrieval environment. Given a question, the policy can issue multiple Search
actions, consume the returned evidence as environment context, and produce a
terminal Answer grounded in the accumulated trajectory.

The complete training lineage is full-trajectory supervised fine-tuning,
preference optimization, and Agentic RL. During RL, AetherSearch concentrates
updates on prompts with useful within-group outcome variation, measures how
retrieved evidence changes canonical-answer likelihood, and assigns both
immediate and delayed credit to Search actions.

The public release provides the strict SFT and DPO trainers, their frozen data
identities and checkpoint repositories, the complete RL training layer, a
qualified reference recipe, and portable topology configuration. Large model
and dataset payloads remain in their linked Hugging Face repositories.

## Highlights

- Multi-turn retrieval with explicit Search and Answer actions.
- Shared Wiki-18 retrieval for SFT/DPO generation, RL, and evaluation, using
  Pyserini BM25 and E5/FAISS Top 20 with RRF (`k=60`) to Top 3.
- Raw outcome-variance filtering focuses updates on high-signal prompts.
- Retrieval utility is evaluated only after prompt filtering.
- Search actions receive both immediate and delayed retrieval-based credit.
- Turn-level credit drives per-action-token PPO with DAPO Clip-Higher and
  frozen-reference regularization in the default five-GPU recipe.
- Algorithm configuration is decoupled from hardware topology.

## Evaluation Results

📊 Evaluation results across the released Search-R1 evaluation suites.

| Model | NQ | TriviaQA | PopQA | HotpotQA | 2WikiMultiHopQA | Musique | Bamboogle | Overall / Avg. EM | F1 (0–100) | AvgSearch | format_rate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Search-R1 (Qwen2.5-3B Base, PPO) | **0.406** | 0.587 | **0.435** | 0.284 | 0.273 | 0.049 | 0.088 | 0.303 | — | — | — |
| Search-R1 (Qwen2.5-3B Instruct, PPO) | 0.341 | 0.545 | 0.378 | 0.324 | 0.319 | 0.103 | **0.264** | 0.325 | — | — | — |
| AetherSearch | 0.3977 | **0.5877** | 0.4229 | **0.3333** | **0.3985** | **0.1200** | 0.2320 | **0.3560** | 43.5 | 2.63 | 97.13% |

EM is reported on a 0–1 scale; F1 uses a 0–100 scale. AvgSearch is the
average number of searches per question. — indicates an unreported metric.

## Quick Start

🚀 The public entrypoint resolves one algorithm recipe, one asset manifest,
and one explicit hardware/qualification profile.

### Install

Install the local package inside an RL environment that already contains the
compatible PyTorch, veRL, vLLM, Ray, and FlashAttention stack:

```bash
python -m pip install -e .
```

### Configure local paths

Create the machine-local environment configuration:

```bash
cp environment/env.template.sh environment/env.local.sh
# Edit environment/env.local.sh, then:
source environment/env.local.sh
```

### Validate

Run the lightweight source, shell, and configuration checks, then resolve the
released hardware recipe without starting services:

```bash
bash scripts/validate_static.sh
bash scripts/train_rl.sh --dry-run
```

The default [5×48 GiB recipe](recipes/rl/train_5x48gb.yaml) uses portable
topology and resource checks. The [4×48 GiB reference recipe](recipes/rl/train_4x48gb.yaml)
provides the reference policy settings and GPU layout.

### Train

Start RL training with the default five-GPU recipe.

```bash
bash scripts/train_rl.sh
```

The recipe assigns physical GPU 0 to retrieval and asynchronous training-time
evaluation, and physical GPUs 1–4 to the four-rank FSDP2 learner and four
single-GPU vLLM replicas. Training rollouts use `top_p=1.0` and
`gpu_memory_utilization=0.5`. The actor update, old-policy forward, and
reference forward each use a dynamic budget of 32,768 input tokens per
learner GPU. Every 20-update evaluation uses all 1,400 questions from
`muradil211/AetherSearch_Eval_1400`. Each run directory contains its resolved
configuration. [RL recipe documentation](recipes/rl/README.md)

### Shared retrieval

SFT teacher generation, DPO preference generation, RL rollout, and evaluation
share the Wiki-18 retriever. Each query recalls 20 candidates from
Pyserini/Lucene BM25 and 20 from E5-base-v2/FAISS FlatIP. Each branch
contributes `1 / (60 + rank)` for each document it returns, with ranks
starting at one. The service merges by document ID and returns the top three.

The shared GPU profile uses FP16 for the E5 model and for vector storage in
`GpuIndexFlatIP`. The `/health` endpoint exposes both settings.
`configs/retriever_external.yaml` defines the retrieval policy. The
`runtime.retriever` profile supplies batching and GPU loading settings.
[Retriever configuration and health checks](runtime_assets/retriever/README.md)

For SFT or DPO data generation, start the same retriever independently.

```bash
bash scripts/launch_retriever.sh --retriever-only recipes/rl/train_5x48gb.yaml
```

## Training Pipeline

🧭 The complete training lineage is SFT → DPO → Agentic RL.

| Stage | Purpose | Primary locations |
|---|---|---|
| SFT | one-stage cold-start full-trajectory supervision over the frozen 2,600-record dataset | [SFT stage](sft/), [trainer](sft/scripts/train_sft_2600.py), [launcher](sft/scripts/run_train_sft_2600_zero3.sh), [model output repository](https://huggingface.co/muradil211/AetherSearch_SFT) |
| DPO | one-stage preference optimization over the canonical 2,126-pair dataset, starting from the frozen SFT checkpoint | [DPO stage](dpo/), [trainer](dpo/scripts/train_dpo.py), [launcher](dpo/scripts/run_train_dpo_zero3.sh), [data](https://huggingface.co/datasets/muradil211/AetherSearch_DPO), [model output](https://huggingface.co/muradil211/AetherSearch_DPO) |
| RL | search-augmented rollout and policy optimization | [src/agentic_rl/](src/agentic_rl/), [scripts/](scripts/), [recipes/rl/](recipes/rl/) |

The SFT launcher fixes the canonical 2,600-record identity and effective global
batch while discovering the visible local worker topology at launch time. It
does not embed GPU IDs, node addresses, or server-local paths.

The DPO launcher likewise fixes the canonical 2,126-pair identity and global
batch while deriving its worker count from externally visible devices. Its
prompt and retrieved-information masks are enforced before model allocation.

RL starts from the DPO warm-start actor/reference checkpoint; it does not start
directly from the SFT stage.

## Method Overview

AetherSearch first identifies prompts with informative outcome variation, then
measures retrieval utility only for selected groups. Search actions receive
immediate and delayed information-based credit. The default five-GPU learner
applies that credit at each action token under a frozen reference.

<div align="center">

<img src="assets/aethersearch-method.svg" alt="AetherSearch Agentic RL training pipeline" width="100%">

</div>

## Agentic RL Method

> 🧠 **Method at a glance.** AetherSearch samples grouped on-policy
> trajectories, prioritizes prompts by raw terminal-outcome variance, scores
> the utility of retrieved evidence for selected groups, assigns multi-step
> Search and terminal Answer credit, and performs one policy update with
> token-level ratios and clipping.

### 1. Rollout and terminal outcome

For each prompt $p$, the rollout policy samples a fixed group of trajectories:

```math
\left\{\tau_{p,i}\right\}_{i=1}^{G}.
```

A trajectory may contain several model-generated Search actions, their
retrieved environment observations, and one terminal Answer action:

```math
\tau_{p,i}
=
\left(
s_{p,i,1},o_{p,i,1},\ldots,
s_{p,i,T_i},o_{p,i,T_i},a_{p,i}
\right).
```

The public training path is:

```math
\boxed{
\begin{aligned}
&\text{on-policy rollout}\\[2pt]
&\quad\rightarrow \text{terminal outcome scoring}\\[2pt]
&\quad\rightarrow \text{high-signal prompt filtering}\\[2pt]
&\quad\rightarrow \text{selected-only retrieval scoring}\\[2pt]
&\quad\rightarrow \text{Search and Answer credit}\\[2pt]
&\quad\rightarrow \text{token-level ratio and clipping}\\[2pt]
&\quad\rightarrow \text{reference regularization}
\end{aligned}
}
```

Terminal outcome and outcome eligibility are distinct. The eligible trajectory
set is:

```math
\mathcal E_p^O
=
\left\{
i:
\texttt{terminal\_answer\_valid}_{p,i}
\land
\texttt{trajectory\_system\_valid}_{p,i}
\right\}.
```

Only trajectories in $\mathcal E_p^O$ enter outcome statistics. For an
eligible trajectory, the task outcome is the best alias-aware token-level F1:

```math
\boxed{
O_{p,i}
=
\max_{a^\star\in\mathcal A_p}
\mathrm{TokenF1}
\left(
\hat a_{p,i},a^\star
\right).
}
```

If the terminal answer or trajectory system is invalid:

```math
O_{p,i}=0.
```

A numeric zero and an ineligible outcome are not equivalent. A valid answer
can receive F1 equal to zero and remain part of peer statistics, whereas an
ineligible trajectory is excluded. The production task reward is token F1,
not exact match.

### 2. High-signal prompt filtering

For each candidate prompt, only outcome-eligible trajectories contribute to
the score. Let $N_p=|\mathcal E_p^O|$. The within-prompt mean and sample
variance are:

```math
\bar O_p
=
\frac{1}{N_p}
\sum_{i\in\mathcal E_p^O}O_{p,i},
```

```math
\boxed{
V_p^O
=
\frac{1}{N_p-1}
\sum_{i\in\mathcal E_p^O}
\left(
O_{p,i}-\bar O_p
\right)^2.
}
```

This is sample variance with $\mathrm{ddof}=1$, not standard deviation or population
variance. The score is zero when fewer than two eligible outcomes are
available. Greater within-group dispersion indicates that the current policy
sometimes performs better and sometimes worse on the same prompt, providing a
stronger relative learning signal.

For intuition:

```text
Prompt A outcomes: [1, 1, 1, 1]  -> variance = 0
Prompt B outcomes: [0, 0, 0, 0]  -> variance = 0
Prompt C outcomes: [1, 0, 1, 0]  -> variance > 0
```

Prompt C is prioritized because its group contains distinguishable outcomes.
The example is binary only for clarity; the production outcome is continuous,
alias-aware token F1.

Prompts are ordered by descending raw variance:

```math
V_{\sigma(1)}^O
\ge
V_{\sigma(2)}^O
\ge
\cdots
\ge
V_{\sigma(P)}^O.
```

The selector retains the shortest prefix whose cumulative raw-variance mass
reaches $\rho$ of the total:

```math
\boxed{
\begin{aligned}
K^\star
&=
\min
\left\{
K:
\sum_{j=1}^{K}V_{\sigma(j)}^O
\ge
\rho\sum_pV_p^O
\right\},\\[2pt]
\rho&=0.9.
\end{aligned}
}
```

```math
\mathcal P_{\mathrm{selected}}
=
\left\{
\sigma(1),\ldots,\sigma(K^\star)
\right\}.
```

The threshold covers 90% of total raw variance mass, not 90% of prompts.
Minimum and maximum prompt counts, refill rounds, and capacity truncation are
separate runtime policies. This filter uses raw terminal-outcome variance
only; retrieval scores and downstream credit signals do not enter prompt
selection. Retrieval utility is computed only for the retained groups.

### 3. Retrieval information gain

For each selected Search action, AetherSearch measures how the retrieved
observation changes the rollout-start policy snapshot's likelihood of a fixed
canonical answer. The canonical answer is the first ground-truth alias:

```text
canonical_answer = aliases[0]
```

The teacher-forced target follows the prefix's retrieval state.

Before any retrieval (prefix zero, also the sole prefix for direct answers):

```text
<think>Reliable prior knowledge is sufficient to answer.</think><answer>{canonical_answer}</answer>
```

After a retrieved observation (prefix indices one and above):

```text
<think>The retrieved evidence now supports the answer.</think><answer>{canonical_answer}</answer>
```

Each state's entire rendered target is tokenized once with special-token insertion
disabled and offset mapping enabled. Character offsets identify the
answer-covering token span $B_{p,s(h)}$, where $s(h)$ is the retrieval state:

- the scaffold and the `<think>`, `<answer>`, and `</answer>` tags are
  teacher-forced context;
- only answer-body tokens contribute to the score;
- the scaffold and answer are not tokenized independently;
- answer token $j$ is scored from its preceding causal logit.

For a trajectory prefix $h$, define the mean answer-body log-probability:

```math
\Phi_p(h)
=
\frac{1}{|B_{p,s(h)}|}
\sum_{j\in B_{p,s(h)}}
\log
\pi_{\theta_{\mathrm{snap}}}
\left(
y_{p,s(h),j}\mid h,y_{p,s(h),1:j-1}
\right),
```

where $\theta_{\mathrm{snap}}$ is the rollout-start policy snapshot. For the
prefixes immediately before and after a retrieved observation:

```math
\boxed{
r^{IG}_{p,i,t}
=
\Phi_p\left(h^+_{p,i,t}\right)
-
\Phi_p\left(h^-_{p,i,t}\right).
}
```

The first difference includes both the new evidence and the switch from the
prior-knowledge scaffold to the retrieved-evidence scaffold. It is not a
fixed-scaffold estimate of evidence gain alone. Subsequent retrieval increments
keep the retrieved-evidence scaffold. A zero-search trajectory has only its
prior-knowledge baseline and no retrieval IG increment.

The mean-log-probability difference follows [IGPO Section 3.2](https://arxiv.org/html/2510.14967v2#S3.SS2).
AetherSearch extends this definition by selecting the scaffold by retrieval state.

This reward definition is versioned as
`exact_ig_state_conditioned_fp32_no_anchor_v5`. Old checkpoint reward state and
v4 audit artifacts cannot qualify this version: regenerate the structural and
FP32 numerical audit on the target runtime before production training.

The score is a difference of mean log-probabilities:

```math
r^{IG}
\ne
\exp\left(\Phi_{\mathrm{post}}\right)
-
\exp\left(\Phi_{\mathrm{pre}}\right).
```

There is no exponentiation. Scoring uses a detached, no-gradient FP32 forward
from the rollout-start snapshot with causal preceding-logit alignment. A
missing or invalid pre/post observation makes the Search action
retrieval-score-ineligible; no raw-score fallback is inserted.

### 4. Multi-step Search credit assignment

**Raw future return.** For trajectory $(p,i)$, let the valid Search positions
be:

```math
\mathcal V_{p,i}
=
\left\{
t:
r^{IG}_{p,i,t}
\text{ is valid}
\right\}.
```

The future retrieval return from Search depth $t$ is:

```math
G^{IG}_{p,i,t}
=
\sum_{\substack{k\ge t\\k\in\mathcal V_{p,i}}}
\gamma^{k-t}r^{IG}_{p,i,k}.
```

The training configuration fixes $\gamma=1$, giving:

```math
\boxed{
G^{IG}_{p,i,t}
=
\sum_{\substack{k\ge t\\k\in\mathcal V_{p,i}}}
r^{IG}_{p,i,k}.
}
```

The ordering is part of the method:

```text
raw retrieval gain
-> raw suffix return
-> independently normalize immediate and return signals
-> mix the normalized signals
```

Invalid positions are omitted from the suffix index set rather than replaced
with artificial zeros.

**Peer normalization.** Search actions are compared only among trajectories
with the same prompt and Search depth. For a valid immediate-gain peer set:

```math
\mathcal I_{p,t}
=
\left\{
i:
r^{IG}_{p,i,t}
\text{ is valid}
\right\},
\qquad
n_{p,t}=|\mathcal I_{p,t}|.
```

For either immediate gain or raw future return, population statistics are:

```math
\mu_{p,t}(x)
=
\frac{1}{n_{p,t}}
\sum_{i\in\mathcal I_{p,t}}x_i,
```

```math
\sigma_{p,t}(x)
=
\sqrt{
\frac{1}{n_{p,t}}
\sum_{i\in\mathcal I_{p,t}}
\left(
x_i-\mu_{p,t}(x)
\right)^2
}.
```

Normalization uses population standard deviation ($\mathrm{ddof}=0$):

```math
Z_{p,t}(x_i)
=
\frac{x_i-\mu_{p,t}(x)}
{\sigma_{p,t}(x)+\epsilon},
\qquad
\epsilon=10^{-6}.
```

If $\sigma_{p,t}^2\le10^{-12}$, that signal is exactly zero. Immediate and
future-return statistics are independent:

```math
A^{\mathrm{local}}_{p,i,t}
=
Z_{p,t}\left(r^{IG}_{p,i,t}\right),
```

```math
A^{\mathrm{return}}_{p,i,t}
=
Z_{p,t}\left(G^{IG}_{p,i,t}\right).
```

With at least two valid peers, Search credit is:

```math
\boxed{
A^{\mathrm{search}}_{p,i,t}
=
\frac12A^{\mathrm{return}}_{p,i,t}
+
\frac12A^{\mathrm{local}}_{p,i,t}.
}
```

A zero-variance signal remains a zero contribution; the other half is not
reweighted.

**Sparse-peer fallback.** Terminal outcomes are population-normalized within
each prompt:

```math
\mu_p^O
=
\frac{1}{N_p}
\sum_{i\in\mathcal E_p^O}O_{p,i},
```

```math
\sigma_p^O
=
\sqrt{
\frac{1}{N_p}
\sum_{i\in\mathcal E_p^O}
\left(
O_{p,i}-\mu_p^O
\right)^2
},
```

```math
Z^O_{p,i}
=
\frac{O_{p,i}-\mu_p^O}
{\sigma_p^O+\epsilon}.
```

If the outcome is ineligible or its variance is at most $10^{-12}$, then
$Z^O_{p,i}=0$. The complete Search-credit rule for policy-eligible actions is:

```math
\boxed{
\begin{aligned}
&A^{\mathrm{search}}_{p,i,t}=\\[2pt]
&\begin{cases}
\begin{aligned}
&\tfrac12A^{\mathrm{return}}_{p,i,t}\\[1pt]
&{}+\tfrac12A^{\mathrm{local}}_{p,i,t},
\end{aligned}
&
n_{p,t}\ge2,
\\[8pt]
Z^O_{p,i},
&
n_{p,t}=1,
\\[6pt]
0,
&
\begin{aligned}
&\text{retrieval score}\\[1pt]
&\text{unavailable or invalid}.
\end{aligned}
\end{cases}
\end{aligned}
}
```

The single-peer fallback uses terminal outcome only and does not add format
credit. An unavailable score is a separate fail-closed case. Search actions
that are ineligible for policy credit are excluded from actor optimization.

**Recorded trajectory cases.** The
[Search-credit case study](docs/search-credit-case-study.md) examines actual
historical trajectories, with complete peer-group data and three figures.
It documents process credit that differs from the terminal task outcome,
delayed-return attribution, and the boundaries of singleton fallback and
all-negative terminal peer groups. These cases illustrate the credit rule;
they do not validate the current v5 scorer or replace controlled ablations.

### 5. Answer credit and token masking

Let the terminal format indicator be $`F_{p,i}\in\{0,1\}`$. Format credit is
centered within the rollout group but is not divided by a standard deviation:

```math
A^{\mathrm{format}}_{p,i}
=
F_{p,i}
-
\frac1G\sum_{j=1}^{G}F_{p,j}.
```

Terminal Answer credit is:

```math
\boxed{
\begin{aligned}
A^{\mathrm{answer}}_{p,i}
&=
\lambda_OZ^O_{p,i}
+
\lambda_FA^{\mathrm{format}}_{p,i},\\[2pt]
\lambda_O&=\lambda_F=1.
\end{aligned}
}
```

Retrieval gain is not routed into terminal Answer credit.

Credit is expanded only to real model-generated policy spans:

```math
\text{Search action tokens}
\mapsto
A^{\mathrm{search}}_{p,i,t},
\qquad
\text{terminal Answer tokens}
\mapsto
A^{\mathrm{answer}}_{p,i}.
```

Retrieved observations such as `<information>...</information>` are
environment context, not actor actions:

```math
\boxed{
\begin{aligned}
&m^{\mathrm{policy}}_j=0\\[2pt]
&\text{for environment-observation tokens}.
\end{aligned}
}
```

System, user, prompt, padding, and non-model fallback tokens are also masked
out. They provide context to the policy but receive no actor credit.

### 6. Per-token policy optimization with turn-level credit

Each valid action token $j$ in turn $t$ receives the turn advantage $A_t$.
The default five-GPU learner uses the IGPO-style per-token likelihood ratio.
Current-policy log-probabilities retain gradients and the pre-update learner
actor supplies detached old-policy log-probabilities.

```math
\boxed{
\rho_j=
\exp\!\left[
\begin{aligned}
&\log\pi_\theta(x_j\mid x_{1:j-1})\\[2pt]
&\quad-\log\pi_{\mathrm{old}}(x_j\mid x_{1:j-1})
\end{aligned}
\right].
}
```

**DAPO Clip-Higher.** Each action token is clipped independently using the
fixed range $[0.80,1.28]$. All Search and Answer action tokens use the same
thresholds. The upper side saturates the surrogate for positive advantages,
and the lower side saturates it for negative advantages.

```math
J_j=\min\!\left[
\rho_j A_{t(j)},
\mathrm{clip}(\rho_j,0.80,1.28)A_{t(j)}
\right].
```

The [five-GPU recipe](recipes/rl/train_5x48gb.yaml) uses these settings.

```yaml
policy:
  strict_on_policy: true
  ratio_level: token
  clipping_mode: dapo_clip_higher_token_level
  clip_epsilon_low: 0.20
  clip_epsilon_high: 0.28
  ppo_epochs: 1
  optimizer_mini_steps: 1
  optimizer_steps_per_successful_update: 1
```

All learner micro-batches accumulate gradients before that single optimizer
step. At this point the current and old actor have the same weights, so
$\rho_j$ starts at one up to numerical precision while the current
log-probability remains differentiable. The update metrics report the ratio
distribution over valid action tokens and the fractions whose surrogate is
clipped on either side.

**Reference regularization.** The default five-GPU learner uses veRL's
sampled-action k3 against a frozen reference at each valid action token.
With

```math
\begin{aligned}
\Delta_j^{\mathrm{ref}}
&= \log\pi_{\mathrm{ref}}(x_j\mid s_j)\\[2pt]
&\quad - \log\pi_\theta(x_j\mid s_j),
\end{aligned}
```

it computes

```math
K_j=\exp(\Delta_j^{\mathrm{ref}})-\Delta_j^{\mathrm{ref}}-1.
```

The reference scores are detached. The combined loss is

```math
\boxed{
\mathcal L
=
-J_{\mathrm{task}}
+
\beta_{\mathrm{KL}}\mathcal L_{\mathrm{KL}},
\qquad
\beta_{\mathrm{KL}}=0.01.
}
```

**Balanced reduction.** Eligible action-token values are first averaged
within each trajectory:

```math
J_{p,i}
=
\frac{1}{|\mathcal A_{p,i}|}
\sum_{j\in\mathcal A_{p,i}}J_{p,i,j}.
```

Trajectory means are then averaged within each prompt:

```math
J_p
=
\frac1G
\sum_{i=1}^{G}J_{p,i}.
```

Finally, prompt means are averaged globally:

```math
J_{\mathrm{task}}
=
\frac{1}{|\mathcal P|}
\sum_{p\in\mathcal P}J_p.
```

The same token → trajectory → prompt balancing is applied to KL. This avoids
giving longer trajectories more weight solely because they contain more
eligible action tokens.

The [published four-GPU reference recipe](recipes/rl/train_4x48gb.yaml)
uses geometric-mean turn ratios, adaptive turn clipping with base widths
`0.003 / 0.004`, and full-vocabulary forward KL.

### 7. Compact algorithm

```text
Input:
    candidate prompts
    G on-policy trajectories per prompt

1. Score terminal answers with alias-aware token F1.

2. Compute within-prompt outcome sample variance.
   Rank prompts by raw variance and retain the shortest prefix
   carrying at least 90% of total raw variance mass.

3. For retained prompts only, measure the canonical-answer
   log-likelihood change produced by each retrieval.

4. Sum future raw retrieval gains from every valid Search turn.

5. Normalize immediate and delayed-return signals among
   trajectories sharing the same prompt and Search depth.

6. Assign Search credit:
       >= 2 peers: 0.5 * delayed + 0.5 * immediate
       1 peer: normalized terminal outcome
       unavailable retrieval score: 0

7. Assign terminal Answer credit from normalized task outcome
   plus centered format correctness.

8. Expand turn credit to policy-generated tokens only.

9. Compute a separate new/old likelihood ratio for every valid action token.

10. Apply DAPO Clip-Higher with fixed ratio bounds [0.80, 1.28].

11. Add frozen-reference k3 KL with coefficient 0.01.

12. Reduce:
       action tokens -> trajectory -> prompt -> global mean.

13. Perform one strict on-policy optimizer update.
```

### 8. Interpretation boundary

Search credit compares actions that share the same prompt and Search depth,
were actually executed, and have valid retrieval scores. A positive
$A^{\mathrm{search}}$ therefore means:

```text
This Search performed better than eligible peer Searches
at the same prompt and depth.
```

It does not directly estimate the same-state counterfactual:

```math
Q(s_t,\mathrm{Search})
-
Q(s_t,\mathrm{AnswerNow}).
```

The current estimator is therefore not a direct Search-versus-stop
counterfactual estimator. It does not establish that searching was better
than stopping immediately. This is an interpretation boundary of the
estimator, not a runtime failure.

**Code map**

| Component | Source |
|---|---|
| rollout | `src/agentic_rl/rollout/` |
| terminal scoring | `src/agentic_rl/outcome/` |
| prompt filtering | `src/agentic_rl/selection/` |
| retrieval scoring | `src/agentic_rl/exact_ig/` |
| credit assignment | `src/agentic_rl/advantage/` |
| policy optimization | `src/agentic_rl/policy/` |
| runtime integration | `src/agentic_rl/runtime/` |

## Over-Search Improvement

**Research proposal; not yet implemented or experimentally validated.**
This AetherSearch improvement adds a correction for redundant searches
to the existing mixed Search credit. It is motivated by the
[recorded singleton and terminal-peer cases](docs/search-credit-case-study.md).
The [full proposal](docs/over-search-improvement.md) specifies the
judge labels, integration contract, derivations, and evaluation requirements.

### Query-only knowledge probe

For each eligible Search query $q_{i,t}$, an isolated branch uses the same
frozen rollout policy to generate a closed-book answer $`a^{prior}_{i,t}`$.
It receives the query and a fixed instruction, without the retrieved
observation $`I_{i,t}`$ or trajectory history. The real rollout retains its
existing `<think>`, `<search>`, and `<information>` protocol.

An external judge then evaluates $(q_{i,t},I_{i,t},a^{prior}_{i,t})$:

| Label | Query-level interpretation | Correction |
|---|---|---|
| `OVER` | The prior answer already covers the key information supplied by credible, query-relevant evidence. | $-\beta_{over}$ |
| `NECESSARY` | The prior answer lacks a key fact supplied by the evidence. | Zero; no additional bonus |
| `UNCERTAIN` | Ambiguous query, partial coverage, or insufficient/conflicting evidence. | Mask the correction; retain the base credit |

Probe or judge failure also masks only the correction. This is retrospective
training supervision: the actual observation is needed for judgment.

### Unified Search-credit rule

Preserve the existing local/return mixture and singleton fallback:

```math
A^{base}_{i,t}
=\begin{cases}
\tfrac12 A^{loc,IG}_{i,t}+\tfrac12 A^{ret,IG}_{i,t},&n_{peer}\ge2,\\[4pt]
Z^O_i,&n_{peer}=1.
\end{cases}
```

For an accepted judgment let
$`o^{over}_{i,t}=m^J_{i,t}\mathbf1[z_{i,t}=\mathrm{OVER}]`$, where $m^J$ masks
uncertain or failed judgments. For existing policy- and IG-eligible Searches:

```math
\boxed{
\begin{aligned}
A^{search,new}_{i,t}
&=A^{base}_{i,t}-\beta_{over}o^{over}_{i,t},\\[2pt]
\beta_{over}&\ge0.
\end{aligned}
}
```

The coefficient is in advantage units and is separate from $\beta_{KL}$.
The penalty is applied to the current Search after base normalization; raw IG,
its suffix return, and Answer credit retain their existing roles. Invalid IG
keeps the existing zero-credit behavior. **The combined advantage is not
recentered:** otherwise an identical penalty for an all-`OVER` peer group
would cancel. Here “absolute” means uncentered relative to peers, not a
guaranteed estimate of whether the trajectory should stop.

### How it addresses the two observed boundaries

The numbers below use real U325 base advantages with **hypothetical judge
labels**. They are calculations, not measured results of the new design;
the displayed coefficients are illustrative and have not been tuned.

| Recorded case | Base advantage | Assumed label | New advantage at $\beta_{over}=1$ | New advantage at $\beta_{over}=2$ |
|---|---|---|---|---|
| Terminal group, trajectory 10, Search 5 | +0.5324 | `OVER` | −0.4676 | −1.4676 |
| Singleton trajectory 15, Search 4 | +1.5269 | `OVER` | +0.5269 | −0.4731 |
| Same singleton trajectory, Search 5 | +1.5269 | `NECESSARY` | +1.5269 | +1.5269 |

**Singleton:** the correction supplies a step-specific signal even with one
peer. Different labels can separate steps that originally inherited the
same $Z^O$. Identical labels still produce identical corrections.

**All-negative terminal peers:** a Search can receive a penalty despite
being above a negative peer mean. An `OVER` label makes positive base credit
negative exactly when $`\beta_{over}\gt A^{base}`$. A negative IG alone does not
imply `OVER`, so the proposal does not automatically reverse every
negative-IG/positive-advantage case.

![Conditional effect of the over-search correction on recorded base advantages, assuming OVER labels.](assets/figures/over-search-conditional-correction.png)

The proposal adds an independently judged redundancy signal while retaining
the mixed IG design. It can correct the two boundary cases **when the label
is appropriate and the penalty is sufficient**. The query-only probe can
miss facts already available in trajectory history, and knowing an answer
does not rule out verification or grounding value. Thus this is not a full
same-state Search-versus-stop counterfactual estimator. Judge calibration,
penalty sensitivity, answer quality, under-search, and compute cost require
controlled evaluation.

The [full design](docs/over-search-improvement.md) explains the scoring branch
and conditions for improvement. The
[calculation script](docs/scripts/build_over_search_illustration.py) reproduces
the conditional examples and figure.

## RL and DPO Alternating Training

**Second improvement proposal; not yet implemented or experimentally validated.**
Every **100 successful RL updates**, AetherSearch would pause exploration,
construct a small set of verified next-action preferences from its current
policy, run a short DPO correction, and resume RL with fresh rollouts.
This complements the preceding over-search correction by targeting observed
decision errors, including newly emerging failure types.

![Alternating RL and DPO: after 100 successful RL updates, freeze the policy and construct up to 256 verified action pairs; run one DPO epoch if any are accepted, then resume with fresh RL rollouts.](assets/rl-dpo-alternating.svg)

### Construct preferences from current behavior

1. **Observe:** sample eight complete trajectories per training question with
   the frozen current policy and real retrieval. Codex identifies the earliest
   clear, actionable, verifiable error without a fixed failure taxonomy.
2. **Freeze the decision:** preserve the exact pre-action state $x$ and the
   actual faulty next action $a_l$. The rejected action is never fabricated.
3. **Resample:** generate four complete continuations from the same $x$;
   allow up to four more if none passes. If needed, Codex proposes a minimal
   repair: execute a Search through real retrieval and a policy continuation;
   an Answer ends immediately. Both undergo the same verification.
4. **Verify:** require a protocol-valid final answer with **EM = 1**, plus a
   clear local advantage over $a_l$. A chosen Search must be needed at $x$
   and return useful new evidence; a chosen Answer must be correct and
   justified in stopping. Reject ties and uncertainty. **Codex proposes;
   fixed verification gates accept.**
5. **Export:** keep $(x,a_w,a_l)$, with only the next action on each preference
   side. Full continuations and retrieval provenance remain audit evidence.

Policy samples and teacher repairs use the same gates and remaining execution
budget. Gold answers are verification-only inputs; future observations are
excluded from $x$ and repair prompts. Use training-only questions, exclude
evaluation overlap, and retain at most one pair per normalized question.

### Correct briefly, then resume exploration

| Setting | Proposed first version |
|---|---|
| Interval | 100 successful RL optimizer updates; skipped attempts do not count |
| Initial trajectories per question | 8 |
| Complete resamples per frozen prefix | 4, then up to 4 additional attempts if needed |
| Accepted pairs per phase | Target 256; use fewer when verification or collection budgets limit yield |
| DPO duration | One epoch over the phase's fresh accepted pairs |
| Actor / frozen DPO reference | Both start from the current RL checkpoint $\pi_k$ |

The DPO phase produces $\pi_k^+$. Its reference stays frozen for that phase
and is refreshed at the next boundary. Train only on the chosen/rejected
action tokens; the shared prefix is masked. If no pair passes verification,
skip DPO rather than weaken the gates.

After DPO, synchronize the new actor and rollout policy, refresh old-policy
and reward-scoring snapshots, and invalidate old rollout-derived training
signals. Resume RL at update $k+1$ with fresh trajectories from $\pi_k^+$.
Policy revisions and DPO steps have separate counters; DPO steps do not
advance the RL schedule. Optimizer handoff must be explicitly configured.

This design aims to turn current-policy mistakes into targeted training
corrections. Its effect on answer quality, search efficiency, and total cost
requires controlled evaluation. The
[full second-improvement design](docs/rl-dpo-alternating-improvement.md)
specifies the loss, verification boundaries, and phase handoff.

## Reproducibility & Configuration

⚙️ Reproduction is composed from five independent configuration layers:

| Layer | Responsibility |
|---|---|
| experiment | what algorithm and schedule to run |
| assets | which model, data, tokenizer, and retriever artifacts to use |
| hardware | which physical resources and role placement are available |
| runtime | how Ray, veRL, FSDP2, and vLLM map onto those resources |
| qualification | whether the configuration exactly matches the official reference |

`environment/env.local.sh` supplies machine-local paths and Python
interpreters. Asset checksums live in `configs/assets/`; hardware roles and
Ray resources live in YAML. `TopologyPlan` is the runtime topology source of
truth and derives visible CUDA IDs, learner world size, Ray bundles, and
rollout DP/TP compatibility fields.

For another server, provide a user-owned hardware/runtime YAML, set
`qualification.mode: portable`, and keep the algorithm configuration
unchanged. Generic non-reference layouts are covered by CPU-only synthetic
configuration tests. That coverage demonstrates configuration portability;
it does not establish GPU-memory fit, runtime compatibility, training
stability, throughput, or production qualification.

## Repository Layout

- `sft/`: SFT-2600 data metadata, strict full-trajectory trainer, ZeRO-3
  launcher/configuration, and dependency pins.
  The full JSONL payload is hosted on
  [Hugging Face Datasets](https://huggingface.co/datasets/muradil211/AetherSearch_SFT).
  The SFT-2600 checkpoint release repository is
  [muradil211/AetherSearch_SFT](https://huggingface.co/muradil211/AetherSearch_SFT).
- `dpo/`: canonical preference-data metadata, strict prompt/information mask
  construction, DPO objective, BF16 ZeRO-3 launcher/configuration, dependency
  pins, and source checks. The complete data is hosted at
  [muradil211/AetherSearch_DPO](https://huggingface.co/datasets/muradil211/AetherSearch_DPO),
  and the resulting checkpoint is hosted at
  [muradil211/AetherSearch_DPO](https://huggingface.co/muradil211/AetherSearch_DPO).
- `src/agentic_rl/`: RL training, rollout, credit assignment, policy loss,
  retriever, checkpoint, and runtime adapter code.
- `scripts/`: launch, preflight, resume, validation, and operational scripts
  for the RL training stage; see `scripts/README.md` for public versus
  historical entrypoints.
- `recipes/rl/`: the default five-GPU RL recipe and the four-GPU reference recipe.
- `configs/`: algorithm, hardware/topology, asset-manifest, qualification,
  retriever, stage, and retrieval-scoring runtime configuration; see
  `configs/README.md` for their portability boundary.
- `runtime_assets/`: local runtime assets required by the training launcher.
- `tests/`: unit and integration checks for the training code.
- `environment/`: observed package versions and environment template.

## Release Scope

📦 The public repository covers SFT and DPO data metadata, their strict
training implementations, and the complete Agentic RL training layer. The SFT
reproduction path is pinned to the frozen 2,600-record dataset. The DPO stage
starts from the SFT checkpoint and uses all 2,126 public preference pairs with
the code under `dpo/`. The linked Hugging Face repositories contain the released
model and dataset artifacts.

Large model weights, optimizer-state checkpoints, eval result bundles, report
archives, and runtime snapshots are intentionally not committed to this GitHub
repository. Public model and data artifacts are linked from Hugging Face above.

## Acknowledgements

AetherSearch builds on [Search-R1](https://github.com/PeterGriffinJin/Search-R1)
and the [Qwen2.5](https://huggingface.co/Qwen/Qwen2.5-3B) model family. Training
and serving use [PyTorch](https://pytorch.org/),
[veRL](https://github.com/verl-project/verl),
[vLLM](https://github.com/vllm-project/vllm), and
[Ray](https://github.com/ray-project/ray); models and datasets are distributed
through [Hugging Face](https://huggingface.co/). Third-party provenance and
license details are recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

## References

The following verified upstream works informed the method and implementation.
Source-code provenance for audited implementations and paper-level provenance
for literature references are recorded in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

1. Guoqing Wang et al. **Information Gain-based Policy Optimization: A Simple
   and Effective Approach for Multi-Turn Search Agents.**
   [Paper: arXiv:2510.14967](https://arxiv.org/abs/2510.14967) ·
   [Code](https://github.com/GuoqingWang1/IGPO). Audited code revision:
   [`64165e2741ed8801f977948c8128080ce87b4101`](https://github.com/GuoqingWang1/IGPO/commit/64165e2741ed8801f977948c8128080ce87b4101).
2. Zihan Wang et al. **RAGEN-2: Reasoning Collapse in Agentic RL.**
   [Paper: arXiv:2604.06268](https://arxiv.org/abs/2604.06268).
3. Naifan Zhang et al. **MICA: Multi-granularity Intertemporal Credit
   Assignment for Long-Horizon Emotional Support Dialogue.**
   [Paper: arXiv:2603.06194](https://arxiv.org/abs/2603.06194).
4. Dingwei Chen et al. **A²TGPO: Agentic Turn-Group Policy Optimization with
   Adaptive Turn-level Clipping.**
   [Paper: arXiv:2605.06200](https://arxiv.org/abs/2605.06200) ·
   [Code](https://github.com/CuSO4-Chen/A-TGPO). Audited code revision:
   [`f3121f772b267e6d4980e2455e1956316c0ff997`](https://github.com/CuSO4-Chen/A-TGPO/commit/f3121f772b267e6d4980e2455e1956316c0ff997).
5. Qiying Yu et al. **DAPO: An Open-Source LLM Reinforcement Learning System
   at Scale.** [Paper: arXiv:2503.14476](https://arxiv.org/abs/2503.14476).

### Citing AetherSearch

A formal project citation will be added with the corresponding technical
report. Until then, please cite the verified upstream works above when using
their respective concepts.

## License

A project-level license has not yet been added to this repository. Source
visibility does not itself grant reuse rights. Third-party components remain
subject to their respective licenses; see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
