from __future__ import annotations

import copy
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from agentic_rl.config import ConfigError, load_config
from agentic_rl.runtime import verl_runtime_adapter
from agentic_rl.runtime.learner_batch import (
    PreparedTrajectory,
    build_synchronized_microbatch_rounds,
)
from agentic_rl.runtime.verl_config import (
    RuntimeConfigurationError,
    assert_dynamic_on_policy_sampling,
    build_verl_config,
)


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RECIPE = ROOT / "recipes" / "rl" / "train_5x48gb.yaml"


def _launcher_config(tmp_path, *, recipe=None):
    # Dry-run checks paths for existence. These fixtures carry no model or data.
    audit = tmp_path / "audit"
    audit.mkdir()
    (audit / "audit_status.json").write_bytes(
        (ROOT / "configs" / "exact_ig_fast_path_audit_status.json").read_bytes()
    )
    placeholders = {}
    for key in (
        "SEARCH_R1_ROOT", "ACTOR_MODEL", "REFERENCE_MODEL", "TRAIN_DATA",
        "VALIDATION_DATA", "CORPUS_PATH", "BM25_INDEX_PATH", "DENSE_INDEX_PATH",
        "DENSE_ENCODER_PATH",
    ):
        path = tmp_path / key.lower()
        path.touch()
        placeholders[f"AETHERSEARCH_{key}"] = str(path)
    environment = {
        **os.environ,
        **placeholders,
        "AETHERSEARCH_PROJECT_ROOT": str(ROOT),
        "AETHERSEARCH_WORKSPACE": str(tmp_path),
        "AETHERSEARCH_ENV_FILE": str(ROOT / "environment" / "env.template.sh"),
        "AETHERSEARCH_ENV_SCRIPT": str(ROOT / "environment" / "env.template.sh"),
        "AETHERSEARCH_EXACT_IG_AUDIT_ROOT": str(audit),
        "AETHERSEARCH_ASSET_MANIFEST": str(ROOT / "configs" / "assets" / "aethersearch_release_v1.yaml"),
        "AETHERSEARCH_RL_PYTHON": sys.executable,
        "AETHERSEARCH_RETRIEVER_PYTHON": sys.executable,
        "AETHERSEARCH_QUALIFICATION_MODE": "portable",
    }
    command = ["bash", "scripts/train_rl.sh", "--dry-run", "--run-dir", str(tmp_path)]
    if recipe is not None:
        command += ["--config", str(recipe)]
    result = subprocess.run(
        command, cwd=ROOT, env=environment, check=True, capture_output=True, text=True
    )
    assert "AETHERSEARCH_RL_DRY_RUN=PASS" in result.stdout
    assert "services_started=false" in result.stdout
    return load_config(tmp_path / "configs" / "resolved_config.yaml")


def test_five_gpu_training_entry_resolves_all_three_budgets(tmp_path):
    config = _launcher_config(tmp_path)
    effective = build_verl_config(config, require_optimizer=True).actor_rollout_ref
    assert config["policy"]["kl_estimator"] == "k3"
    assert config["policy"]["full_vocab_reference_kl"] is False
    assert config["policy"]["ratio_level"] == "token"
    assert config["policy"]["clipping_mode"] == "dapo_clip_higher_token_level"
    assert config["policy"]["clip_epsilon_low"] == 0.20
    assert config["policy"]["clip_epsilon_high"] == 0.28
    assert effective.project_learner_clipping_mode == "dapo_clip_higher_token_level"
    assert effective.actor.clip_ratio_low == 0.20
    assert effective.actor.clip_ratio_high == 0.28
    assert effective.project_learner_logprob_backend == "verl_torch"
    assert effective.project_learner_kl_estimator == "k3"
    assert effective.model.use_fused_kernels is False
    assert effective.actor.use_dynamic_bsz is True
    assert effective.rollout.log_prob_use_dynamic_bsz is True
    assert effective.ref.log_prob_use_dynamic_bsz is True
    assert effective.actor.ppo_max_token_len_per_gpu == 32768
    assert effective.rollout.log_prob_max_token_len_per_gpu == 32768
    assert effective.ref.log_prob_max_token_len_per_gpu == 32768
    assert effective.actor.fsdp_config.optimizer_offload is True
    assert effective.actor.fsdp_config.param_offload is False
    assert effective.actor.ppo_micro_batch_size_per_gpu is None
    assert effective.rollout.log_prob_micro_batch_size_per_gpu is None
    assert effective.ref.log_prob_micro_batch_size_per_gpu is None
    assert effective.actor.ulysses_sequence_parallel_size == 1
    assert effective.actor.fsdp_config.fsdp_size == 4
    assert effective.actor.ppo_epochs == 1
    assert effective.hybrid_engine is True
    assert effective.rollout.free_cache_engine is True
    assert effective.rollout.tensor_model_parallel_size == 1
    assert effective.rollout.max_model_len == 8192
    assert effective.rollout.max_num_seqs == 64
    assert effective.rollout.max_num_batched_tokens == 8192
    assert effective.rollout.gpu_memory_utilization == 0.5
    assert effective.rollout.top_p == 1.0
    assert_dynamic_on_policy_sampling(config)


def test_dynamic_learner_rejects_filtered_behavior_distribution(tmp_path):
    config = _launcher_config(tmp_path)
    config["rollout"]["sampling_top_p"] = 0.95
    with pytest.raises(RuntimeConfigurationError, match="sampling_top_p=0.95"):
        assert_dynamic_on_policy_sampling(config)


def test_recipe_overrides_each_budget_independently(tmp_path):
    override = tmp_path / "override.yaml"
    override.write_text(
        f"extends: {DEFAULT_RECIPE}\n"
        "runtime:\n"
        "  learner:\n"
        "    ppo_max_token_len_per_gpu: 10240\n"
        "    old_log_prob_max_token_len_per_gpu: 12288\n"
        "    ref_log_prob_max_token_len_per_gpu: 14336\n"
        "    optimizer_offload: false\n",
        encoding="utf-8",
    )
    config = _launcher_config(tmp_path, recipe=override)
    roles = build_verl_config(config, require_optimizer=True).actor_rollout_ref
    assert roles.actor.ppo_max_token_len_per_gpu == 10240
    assert roles.rollout.log_prob_max_token_len_per_gpu == 12288
    assert roles.ref.log_prob_max_token_len_per_gpu == 14336
    assert roles.rollout.max_num_batched_tokens == 8192
    assert roles.actor.fsdp_config.optimizer_offload is False

    learner = config["runtime"]["learner"]
    learner["ref_log_prob_max_token_len_per_gpu"] = "8192"
    with pytest.raises(ConfigError, match="ref_log_prob_max_token_len_per_gpu.*integer"):
        build_verl_config(config, require_optimizer=True)
    learner["ref_log_prob_max_token_len_per_gpu"] = 14336
    learner["optimizer_offload"] = "false"
    with pytest.raises(ConfigError, match="optimizer_offload must be a boolean"):
        build_verl_config(config, require_optimizer=True)


def test_fused_learner_rejects_inconsistent_or_unsupported_modes(tmp_path):
    config = _launcher_config(tmp_path)
    learner = config["runtime"]["learner"]
    learner["logprob_backend"] = "triton"
    with pytest.raises(ConfigError, match="logprob_backend"):
        build_verl_config(config, require_optimizer=True)
    learner["logprob_backend"] = "eager"
    with pytest.raises(ConfigError, match="pairs verl_torch with k3"):
        build_verl_config(config, require_optimizer=True)
    learner["logprob_backend"] = "verl_torch"
    for estimator in ("k3+", "bogus"):
        config["policy"]["kl_estimator"] = estimator
        with pytest.raises(ConfigError, match="policy.kl_estimator"):
            build_verl_config(config, require_optimizer=True)
    config["policy"]["kl_estimator"] = "k3"
    learner["use_dynamic_bsz"] = False
    with pytest.raises(ConfigError, match="k3 learner requires dynamic"):
        build_verl_config(config, require_optimizer=False)


def _trajectory(name, length, *, prompt="prompt-0", dense_actions=False):
    action_positions = (1, length - 1, 2) if dense_actions else (length - 1,)
    mask = tuple(index in action_positions for index in range(length))
    advantage = (ord(name[0]) % 7 - 3) / 3
    turn_ids = [-1] * length
    if dense_actions:
        turn_ids[1] = turn_ids[2] = 0
    turn_ids[-1] = 1 if dense_actions else 0
    return PreparedTrajectory(
        record=SimpleNamespace(
            input_ids=tuple((ord(name[0]) + index) % 11 + 1 for index in range(length)),
            policy_mask=mask,
            turn_ids=tuple(turn_ids),
            prompt_global_id=prompt,
            trajectory_id=name,
            action_token_count=sum(mask),
        ),
        advantage_by_turn={0: advantage, 1: 0.3} if dense_actions else {0: advantage},
        normalized_ig_by_turn={0: 0.4} if dense_actions else {},
        answer_turn_ids=(1,) if dense_actions else (0,),
        expected_turn_ids=(0, 1) if dense_actions else (0,),
    )


def test_padding_and_observations_are_budgeted_at_sp_one():
    long = _trajectory("long", 8192)
    medium = _trajectory("medium", 5000)
    short = _trajectory("short", 1500)
    rounds = build_synchronized_microbatch_rounds(
        ((long,), (medium, short), ()),
        max_token_len_per_gpu=8192,
        pad_token_id=0,
        snapshot_step=5,
        global_prompt_count=1,
        group_size=3,
        action_state_chunk_size=16,
        vocabulary_chunk_size=8192,
        kl_coefficient=0.01,
    )
    # 5000 + 1500 fits the real-token sum, but padding those rows together
    # would exceed the budget. An exact-budget row still fits by itself.
    assert len(rounds) == 2
    real_ids = []
    widths = set()
    for rank_payloads in rounds:
        assert len(rank_payloads) == 3
        for payload in rank_payloads:
            assert payload["input_ids"].numel() <= 8192
            widths.add(payload["input_ids"].shape[1])
            real_ids.extend(
                name
                for name, weight in zip(
                    payload["trajectory_ids"], payload["trajectory_weights"], strict=True
                )
                if weight
            )
    assert sorted(real_ids) == ["long", "medium", "short"]
    assert widths == {1500, 5000, 8192}
    assert all(rank_payloads[2]["trajectory_weights"] == [0.0] for rank_payloads in rounds)


@pytest.mark.parametrize(
    "budget_name",
    (
        "actor.ppo_max_token_len_per_gpu",
        "rollout.log_prob_max_token_len_per_gpu (old policy)",
        "ref.log_prob_max_token_len_per_gpu",
    ),
)
def test_oversized_single_trajectory_has_stage_and_identity(budget_name):
    with pytest.raises(ValueError) as exc:
        build_synchronized_microbatch_rounds(
            ((), (_trajectory("long", 8193),)),
            max_token_len_per_gpu=8192,
            budget_name=budget_name,
            pad_token_id=0,
            snapshot_step=5,
            global_prompt_count=1,
            group_size=1,
            action_state_chunk_size=16,
            vocabulary_chunk_size=8192,
            kl_coefficient=0.01,
        )
    assert budget_name in str(exc.value)
    assert "long" in str(exc.value)
    assert "rank=1, input_tokens=8193, sequence_parallel_size=1" in str(exc.value)


class TinyCausalLM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.config = SimpleNamespace(hidden_size=5, vocab_size=12)
        self.embeddings = torch.nn.Embedding(12, 5)
        self.lm_head = torch.nn.Linear(5, 12, bias=False)
        self.unshard_calls = 0

    def forward(self, input_ids, attention_mask, position_ids, use_cache, return_dict=True):
        assert use_cache is False
        tokens = self.embeddings(input_ids) * attention_mask.unsqueeze(-1)
        states = (tokens.cumsum(dim=1) / (position_ids + 1).unsqueeze(-1)).tanh()
        return SimpleNamespace(logits=self.lm_head(states))

    def unshard(self):
        self.unshard_calls += 1

    def reshard(self):
        pass


class LocalWorkerGroup:
    def __init__(self, workers):
        self.workers = workers
        self.shapes = {}

    def execute_all_sync(self, method, payloads):
        self.shapes.setdefault(method, []).append(
            [payload["input_ids"].numel() for payload in payloads]
        )
        return [
            getattr(worker, method)(payload)
            for worker, payload in zip(self.workers, payloads, strict=True)
        ]


@pytest.mark.parametrize("estimator", ("full_vocab", "k3"))
def test_real_learner_loss_and_dp_gradient_survive_three_different_partitions(
    tmp_path, monkeypatch, estimator
):
    import ray
    from agentic_rl.runtime.fsdp_worker import StrictOnPolicyFSDP2Worker

    config = _launcher_config(tmp_path)
    prepared = (
        tuple(
            _trajectory(name, length, dense_actions=i % 2 == 0)
            for i, (name, length) in enumerate(zip("abcd", (17, 7, 6, 4), strict=True))
        ),
        tuple(
            _trajectory(name, length, prompt="prompt-1", dense_actions=i % 2 == 0)
            for i, (name, length) in enumerate(zip("efgh", (9, 7, 6, 4), strict=True))
        ),
    )
    groups = [SimpleNamespace(prompt_global_id=f"prompt-{index}") for index in range(2)]
    monkeypatch.setattr(verl_runtime_adapter, "prepare_selected_trajectories", lambda *args, **kw: prepared)
    monkeypatch.setattr(verl_runtime_adapter, "_resolve_pad_token_id", lambda _: 0)
    monkeypatch.setattr(ray, "put", lambda payload: payload)
    monkeypatch.setattr(StrictOnPolicyFSDP2Worker, "_learner_device", staticmethod(lambda: torch.device("cpu")))

    def evaluate(dynamic, actor_budget):
        fused = estimator == "k3"
        adapter = verl_runtime_adapter.VerlAttemptRuntimeAdapter(copy.deepcopy(config))
        adapter.config["policy"].update(
            kl_estimator=estimator, full_vocab_reference_kl=not fused
        )
        if not fused:
            adapter.config["runtime"]["learner"]["logprob_backend"] = "eager"
        adapter._rl_world_size = 3
        adapter._last_snapshot_step = 5
        adapter.config["rollout"]["group_size"] = 4
        adapter.config["policy"]["kl_action_state_chunk_size"] = 2
        adapter.config["policy"]["kl_vocabulary_chunk_size"] = 4
        adapter.config["formal_schedule"]["learner_micro_batch_size"] = 2
        adapter.config["runtime"]["learner"].update(
            use_dynamic_bsz=dynamic,
            optimizer_offload=dynamic,
            ppo_max_token_len_per_gpu=actor_budget,
            old_log_prob_max_token_len_per_gpu=27,
            ref_log_prob_max_token_len_per_gpu=45,
        )
        roles = build_verl_config(adapter.config, require_optimizer=True)
        adapter.topology = SimpleNamespace(verl_config=roles)
        adapter.agent_loop_manager = SimpleNamespace(sleep_for_scoring=lambda: None)
        adapter._validate_and_record_search_advantage_components = lambda: None

        workers = []
        for rank in range(adapter._rl_world_size):
            worker = object.__new__(StrictOnPolicyFSDP2Worker)
            worker.config = roles.actor_rollout_ref
            worker._world_size = adapter._rl_world_size
            worker._snapshot_step = adapter._last_snapshot_step
            worker._gate_calibration_channel = None
            worker._zero_grad_calls = 0
            worker._backward_calls = 0
            worker._optimizer_steps = 0
            worker._scheduler_steps = 0
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(12)
                worker.actor_module_fsdp = TinyCausalLM()
                worker.ref_module_fsdp = TinyCausalLM().requires_grad_(False).eval()
            workers.append(worker)
        adapter.worker_group = LocalWorkerGroup(workers)
        rounds = adapter.selected_microbatches(groups)
        old_by_id = {}
        metrics = []
        for worker in workers:
            worker._zero_grad_calls = 1
        for rank_payloads in rounds:
            for payload in rank_payloads:
                for i, name in enumerate(payload["trajectory_ids"]):
                    if payload["trajectory_weights"][i]:
                        assert name not in old_by_id
                        mask = payload["policy_mask"][i]
                        old_by_id[name] = payload["old_logprobs"][i, mask]
                        if fused:
                            ref_row = payload["reference_action_logprobs"][i]
                            with torch.no_grad():
                                inputs = {key: payload[key] for key in (
                                    "input_ids", "attention_mask", "position_ids"
                                )}
                                ref_logits = workers[0].ref_module_fsdp(
                                    **inputs, use_cache=False
                                ).logits[i, :-1][mask[1:]]
                                expected = ref_logits.log_softmax(-1).gather(
                                    1, payload["input_ids"][i, mask, None]
                                ).squeeze(1)
                            assert not ref_row.requires_grad
                            torch.testing.assert_close(ref_row, expected)
            metrics.extend(adapter.worker_group.execute_all_sync(
                "strict_backward_microbatch", rank_payloads
            ))
        assert set(old_by_id) == set("abcdefgh")
        assert all(
            worker._backward_calls == len(rounds)
            and worker._optimizer_steps == worker._scheduler_steps == 0
            and all(parameter.grad is None for parameter in worker.ref_module_fsdp.parameters())
            for worker in workers
        )
        for worker in workers:
            assert worker.ref_module_fsdp.unshard_calls == (
                len(rounds) if dynamic and not fused else 0
            )

        # FSDP2 reduces rank gradients by their mean. The third rank here
        # performs collective fillers only and contributes a zero gradient.
        rank_gradients = [
            torch.cat([parameter.grad.flatten() for parameter in worker.actor_module_fsdp.parameters()])
            for worker in workers
        ]
        assert torch.count_nonzero(rank_gradients[-1]) == 0
        gradient = torch.stack(rank_gradients).mean(dim=0)
        loss = sum(row["total_loss_local_scaled"] for row in metrics) / len(workers)
        return adapter.worker_group.shapes, old_by_id, loss, gradient

    if estimator == "k3":
        from verl.trainer.ppo import core_algos
        from verl.utils.experimental.torch_functional import FusedLinearForPPO

        original_kl = core_algos.kl_penalty
        original_fused = FusedLinearForPPO.forward
        kl_modes = []
        fused_calls = []

        def record_kl(current, reference, mode):
            assert current.requires_grad and not reference.requires_grad
            kl_modes.append(mode)
            result = original_kl(current, reference, mode)
            difference = (reference - current).clamp(-20, 20)
            expected = (difference.exp() - difference - 1).clamp(-10, 10)
            torch.testing.assert_close(result, expected)
            return result

        def record_fused(self, *args, **kwargs):
            fused_calls.append((
                torch.is_grad_enabled(),
                kwargs["vocab_weights"].requires_grad,
                kwargs["temperature"],
            ))
            return original_fused(self, *args, **kwargs)

        monkeypatch.setattr(core_algos, "kl_penalty", record_kl)
        monkeypatch.setattr(FusedLinearForPPO, "forward", record_fused)

    baseline_shapes, baseline_old, baseline_loss, baseline_grad = evaluate(
        estimator == "k3", 39
    )
    dynamic_shapes, dynamic_old, dynamic_loss, dynamic_grad = evaluate(True, 19)
    reference_method = (
        "materialize_reference_logprobs" if estimator == "k3"
        else "materialize_reference_action_hidden"
    )
    budgets = {
        "strict_backward_microbatch": 19,
        "materialize_old_logprobs": 27,
        reference_method: 45,
    }
    if estimator == "k3":
        assert "materialize_reference_action_hidden" not in dynamic_shapes
        assert kl_modes == ["k3"] * (3 * sum(
            len(shapes["strict_backward_microbatch"])
            for shapes in (baseline_shapes, dynamic_shapes)
        ))
        for method, grad, trainable in (
            ("materialize_old_logprobs", False, True),
            ("materialize_reference_logprobs", False, False),
            ("strict_backward_microbatch", True, True),
        ):
            expected = 3 * sum(
                len(shapes[method]) for shapes in (baseline_shapes, dynamic_shapes)
            )
            assert fused_calls.count((grad, trainable, 1.0)) == expected
    else:
        assert reference_method not in baseline_shapes
    for stage, budget in budgets.items():
        assert max(max(shapes) for shapes in dynamic_shapes[stage]) <= budget
    assert len({tuple(map(tuple, dynamic_shapes[stage])) for stage in budgets}) == 3
    for name in baseline_old:
        torch.testing.assert_close(baseline_old[name], dynamic_old[name])
    assert dynamic_loss == pytest.approx(baseline_loss, abs=1e-7)
    torch.testing.assert_close(dynamic_grad, baseline_grad, rtol=1e-5, atol=1e-7)
    assert torch.count_nonzero(dynamic_grad) > 0
