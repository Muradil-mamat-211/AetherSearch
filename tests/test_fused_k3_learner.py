from __future__ import annotations

import os
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import distributed as dist
from torch import multiprocessing as mp

from agentic_rl.policy.reference_kl import actor_to_reference_full_vocab_kl
from agentic_rl.policy.strict_onpolicy_loss import CLIPPING_MODE, DAPO_TOKEN_CLIPPING_MODE
from agentic_rl.runtime.fsdp_worker import StrictOnPolicyFSDP2Worker


def _model():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    config = Qwen2Config(
        vocab_size=97,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        tie_word_embeddings=True,
        pad_token_id=0,
        use_cache=False,
        attn_implementation="eager",
    )
    model = Qwen2ForCausalLM(config)
    assert model.get_input_embeddings().weight is model.lm_head.weight
    return model


def _inputs():
    inputs = {
        "input_ids": torch.tensor([
            [3, 4, 5, 6, 7, 8, 9],
            [0, 0, 14, 15, 16, 17, 18],
            [24, 25, 26, 27, 0, 0, 0],
        ]),
        "attention_mask": torch.tensor([
            [1, 1, 1, 1, 1, 1, 1],
            [0, 0, 1, 1, 1, 1, 1],
            [1, 1, 1, 1, 0, 0, 0],
        ]),
    }
    inputs["position_ids"] = (inputs["attention_mask"].cumsum(1) - 1).clamp_min(0)
    policy_mask = torch.tensor([
        [0, 1, 0, 0, 1, 0, 1],
        [0, 0, 0, 1, 0, 1, 1],
        [0, 1, 0, 1, 0, 0, 0],
    ], dtype=torch.bool)
    return inputs, policy_mask


def _dense_logits(model, inputs, mask):
    return model(**inputs, use_cache=False).logits[:, :-1][mask[:, 1:]]


def _chosen_logprobs(logits, inputs, mask):
    return logits.float().log_softmax(-1).gather(
        1, inputs["input_ids"][mask].unsqueeze(1)
    ).squeeze(1)


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_native_fused_qwen2_scores_and_gradients_match_dense(dtype):
    from verl.trainer.ppo.core_algos import kl_penalty

    torch.manual_seed(53)
    actor = _model().to(dtype)
    actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    reference = _model().to(dtype).requires_grad_(False).eval()
    inputs, mask = _inputs()
    worker = object.__new__(StrictOnPolicyFSDP2Worker)
    original = actor.lm_head.forward
    saved_shapes = []

    def save_tensor(tensor):
        saved_shapes.append(tuple(tensor.shape))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(save_tensor, lambda tensor: tensor):
        scores = worker._forward_fused_action_logprobs(actor, inputs, mask)
    assert actor.lm_head.forward == original
    assert scores.shape == (int(mask.sum()),)
    assert scores.dtype == torch.float32 and scores.requires_grad
    assert (int(mask.sum()), actor.config.vocab_size) not in saved_shapes
    with torch.no_grad():
        reference_scores = worker._forward_fused_action_logprobs(reference, inputs, mask)
        reference_logits = _dense_logits(reference, inputs, mask)
    assert not reference_scores.requires_grad
    dense_logits = _dense_logits(actor, inputs, mask)
    dense_actor = _chosen_logprobs(dense_logits, inputs, mask).to(dtype).float()
    dense_reference = _chosen_logprobs(reference_logits, inputs, mask).to(dtype).float()
    tolerance = 2e-6 if dtype == torch.float32 else 0.03125
    torch.testing.assert_close(scores, dense_actor, rtol=0, atol=tolerance)
    torch.testing.assert_close(reference_scores, dense_reference, rtol=0, atol=tolerance)

    if dtype == torch.bfloat16:
        # The native Torch backend returns scores in the projection dtype.
        # The BF16 path above bounds rounding; compare gradients in FP32 below.
        assert torch.equal(scores, scores.bfloat16().float())
        return

    k3 = kl_penalty(scores, reference_scores, "k3")
    delta = dense_reference - dense_actor
    expected_k3 = torch.exp(delta) - delta - 1
    torch.testing.assert_close(k3, expected_k3, atol=2e-6, rtol=1e-5)
    assert actor.lm_head.weight is actor.get_input_embeddings().weight
    params = tuple(actor.parameters())
    weights = torch.linspace(-1.25, 0.75, scores.numel())
    actual_grad = torch.autograd.grad((scores * weights + 0.01 * k3).sum(), params)
    expected_grad = torch.autograd.grad(
        (dense_actor * weights + 0.01 * expected_k3).sum(), params, retain_graph=True
    )
    for actual, expected in zip(actual_grad, expected_grad, strict=True):
        torch.testing.assert_close(actual, expected, atol=3e-6, rtol=2e-5)
    exact = actor_to_reference_full_vocab_kl(dense_logits, reference_logits, vocabulary_chunk_size=17)
    exact_grad = torch.autograd.grad(exact.mean(), dense_logits, retain_graph=True)[0]
    sampled_grad = torch.autograd.grad(expected_k3.mean(), dense_logits)[0]
    assert not torch.allclose(exact_grad, sampled_grad, atol=1e-5, rtol=1e-4)
    assert all(parameter.grad is None for parameter in reference.parameters())


def test_fused_qwen2_preserves_action_order_across_native_chunks():
    actor = _model().eval()
    input_ids = torch.arange(820).reshape(2, 410) % (actor.config.vocab_size - 1) + 1
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, 390:] = 0
    mask = attention_mask.bool()
    mask[:, 0] = False
    mask[:, 5::7] = False
    assert int(mask.sum()) > 512
    inputs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "position_ids": torch.arange(410).expand_as(input_ids),
    }
    worker = object.__new__(StrictOnPolicyFSDP2Worker)
    with torch.no_grad():
        actual = worker._forward_fused_action_logprobs(actor, inputs, mask)
        expected = _chosen_logprobs(_dense_logits(actor, inputs, mask), inputs, mask)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)


def test_fused_qwen2_rejects_padding_as_first_action_context():
    actor = _model()
    inputs, mask = _inputs()
    mask[1, 2] = True
    worker = object.__new__(StrictOnPolicyFSDP2Worker)
    with pytest.raises(ValueError, match="causal states must be attended"):
        worker._forward_fused_action_logprobs(actor, inputs, mask)


@pytest.mark.parametrize("clipping_mode", (CLIPPING_MODE, DAPO_TOKEN_CLIPPING_MODE))
def test_real_cpu_fsdp2_native_k3_single_update(monkeypatch, clipping_mode):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy
    from torch.distributed.tensor import DTensor
    from verl.utils.fsdp_utils import apply_fsdp2

    fake_pg = pytest.importorskip("torch.testing._internal.distributed.fake_pg")
    dist.init_process_group("fake", rank=0, world_size=1, store=fake_pg.FakeStore())
    try:
        # The fake transport leaves reduce-scatter outputs uninitialized.
        # One rank has no reduction or partitioning, so copy the real gradient.
        def single_rank_reduce_scatter(output, input, group, op):
            assert group.size() == 1 and op in (dist.ReduceOp.SUM, dist.ReduceOp.AVG)
            output.copy_(input)

        monkeypatch.setattr(dist, "reduce_scatter_tensor", single_rank_reduce_scatter)
        torch.manual_seed(71)
        actor = _model()
        actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        reference = _model().requires_grad_(False).eval()
        fsdp = dict(
            mesh=init_device_mesh("cpu", (1,)),
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
            reshard_after_forward=False,
        )
        apply_fsdp2(actor, fsdp, {})
        apply_fsdp2(reference, fsdp, {})
        worker = object.__new__(StrictOnPolicyFSDP2Worker)
        worker.config = SimpleNamespace(
            project_learner_logprob_backend="verl_torch",
            project_learner_clipping_mode=clipping_mode,
            actor=SimpleNamespace(
                use_dynamic_bsz=True,
                fsdp_config=SimpleNamespace(optimizer_offload=True),
                clip_ratio_low=0.20,
                clip_ratio_high=0.28,
            ),
        )
        worker._world_size = 1
        worker.actor_module_fsdp = actor
        worker.ref_module_fsdp = reference
        worker.actor_optimizer = torch.optim.AdamW(actor.parameters(), lr=0.003)
        worker.actor_lr_scheduler = torch.optim.lr_scheduler.StepLR(worker.actor_optimizer, 1)
        worker._snapshot_step = 0
        worker._zero_grad_calls = worker._backward_calls = 0
        worker._optimizer_steps = worker._scheduler_steps = 0
        worker._gate_calibration_channel = None
        monkeypatch.setattr(
            StrictOnPolicyFSDP2Worker, "_learner_device", staticmethod(lambda: torch.device("cpu"))
        )

        inputs, mask = _inputs()
        batch_size = mask.shape[0]
        payload = dict(inputs, policy_mask=mask, snapshot_step=0)
        original_weight = actor.lm_head.weight.to_local().detach().clone()
        payload["old_logprobs"] = worker.materialize_old_logprobs(payload)
        payload["reference_action_logprobs"] = worker.materialize_reference_logprobs(payload)
        payload.update(
            turn_ids=torch.where(mask, 0, -1),
            global_prompt_count=1,
            group_size=batch_size,
            kl_coefficient=0.01,
            trajectory_weights=[1.0] * batch_size,
            expected_turn_ids=[(0,)] * batch_size,
            answer_turn_ids=[(0,)] * batch_size,
            advantage_by_turn=[{0: 1.0}] * batch_size,
            normalized_ig_by_turn=[{}] * batch_size,
            prompt_global_ids=["cpu-fsdp"] * batch_size,
            trajectory_ids=[str(row) for row in range(batch_size)],
        )
        if clipping_mode == DAPO_TOKEN_CLIPPING_MODE:
            # Ratios on opposite sides in the same turn must be clipped
            # separately, in the direction selected by that turn's advantage.
            ratios = torch.tensor([1.6, 0.65, 1.0, 0.5, 1.6, 1.0, 0.7, 1.35])
            payload["old_logprobs"][mask] -= ratios.log()
            payload["advantage_by_turn"] = [{0: 1.0}, {0: -1.0}, {0: 0.0}]
            payload["answer_turn_ids"][0] = ()
            payload["normalized_ig_by_turn"][0] = {0: 6.0}
        worker.strict_zero_grad()
        metrics = worker.strict_backward_microbatch(payload)
        if clipping_mode == DAPO_TOKEN_CLIPPING_MODE:
            assert metrics["ratio_level"] == "token"
            torch.testing.assert_close(
                torch.from_numpy(metrics["token_ratio_values"]), ratios
            )
            assert metrics["clip_fraction"] == pytest.approx(2 / ratios.numel())
            turns = metrics["turn_runtime_metrics"]
            assert [turn["token_clipped_low_count"] for turn in turns] == [0, 1, 0]
            assert [turn["token_clipped_high_count"] for turn in turns] == [1, 0, 0]
            expected_objective = ((1.28 + 0.65 + 1.0) - (0.8 + 1.6 + 1.0)) / 9
            assert metrics["main_objective_local_scaled"] == pytest.approx(
                expected_objective, abs=1e-6
            )
        else:
            assert metrics["ratio_mean"] == pytest.approx(1.0)
        assert metrics["reference_kl_local_scaled"] >= -1e-7
        torch.testing.assert_close(actor.lm_head.weight.to_local(), original_weight)
        assert actor.lm_head.weight is actor.get_input_embeddings().weight
        assert isinstance(actor.lm_head.weight.grad, DTensor)
        assert torch.count_nonzero(actor.lm_head.weight.grad.to_local())
        assert all(parameter.grad is None for parameter in reference.parameters())
        assert worker.strict_clip_gradients(1.0) > 0
        worker.strict_optimizer_step()
        worker.strict_scheduler_step()
        assert not torch.equal(actor.lm_head.weight.to_local(), original_weight)
        assert worker.strict_attempt_counts() == {
            "zero_grad": 1, "backward_microbatches": 1, "optimizer_step": 1, "scheduler_step": 1,
        }
        with pytest.raises(RuntimeError, match="only once"):
            worker.strict_optimizer_step()
    finally:
        dist.destroy_process_group()


def _fsdp2_fused_probe(rank, rendezvous):
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import CPUOffloadPolicy, MixedPrecisionPolicy, OffloadPolicy
    from torch.distributed.tensor import DTensor
    from verl.trainer.ppo.core_algos import kl_penalty
    from verl.utils.fsdp_utils import apply_fsdp2

    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl", rank=rank, world_size=2, init_method=Path(rendezvous).as_uri(),
        timeout=timedelta(seconds=60),
    )
    try:
        torch.manual_seed(71)
        actor = _model().cuda()
        actor.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        reference = _model().cuda().requires_grad_(False).eval()
        common = dict(
            mesh=init_device_mesh("cuda", (2,)),
            reshard_after_forward=False,
            mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        )
        apply_fsdp2(actor, dict(common, offload_policy=OffloadPolicy()), {})
        apply_fsdp2(reference, dict(common, offload_policy=CPUOffloadPolicy()), {})
        assert all(p.to_local().is_cpu for p in reference.parameters())

        worker = object.__new__(StrictOnPolicyFSDP2Worker)
        fsdp = SimpleNamespace(reshard_after_forward=False)
        worker.config = SimpleNamespace(
            project_learner_logprob_backend="verl_torch",
            project_learner_kl_estimator="k3",
            actor=SimpleNamespace(ulysses_sequence_parallel_size=1, fsdp_config=fsdp),
            ref=SimpleNamespace(fsdp_config=fsdp),
            model=SimpleNamespace(use_fused_kernels=False, use_remove_padding=False),
        )
        worker.actor_module_fsdp = actor
        worker.ref_module_fsdp = reference
        worker._snapshot_step = 0
        worker._backward_calls = worker._optimizer_steps = worker._scheduler_steps = 0
        worker._validate_fused_learner()
        inputs, mask = _inputs()
        if rank:
            mask[0, 1] = False
        payload = dict(inputs, policy_mask=mask, snapshot_step=0)
        old = worker.materialize_old_logprobs(payload)[mask].cuda()
        fixed = torch.cat(worker.materialize_reference_logprobs(payload)).cuda()
        assert all(p.to_local().is_cpu for p in reference.parameters())

        current = worker._forward_fused_action_logprobs(
            actor, {key: value.cuda() for key, value in inputs.items()}, mask.cuda()
        )
        torch.testing.assert_close(current, old, rtol=0, atol=0.03125)
        assert current.requires_grad and not fixed.requires_grad
        loss = -current.mean() + 0.01 * kl_penalty(current, fixed, "k3").mean()
        loss.backward()
        tied = actor.get_input_embeddings().weight
        assert tied is actor.lm_head.weight
        assert isinstance(tied.grad, DTensor)
        assert torch.isfinite(tied.grad.to_local()).all()
        assert torch.count_nonzero(tied.grad.to_local())
        assert all(p.grad is None and p.to_local().is_cpu for p in reference.parameters())
    finally:
        dist.destroy_process_group()


def test_cuda_two_rank_fsdp2_olds_refs_and_fused_actor_backward(tmp_path):
    if os.environ.get("AETHERSEARCH_NO_GPU") == "1" or torch.cuda.device_count() < 2:
        pytest.skip("Fused Qwen2/FSDP2 device-lifecycle probe requires two BF16 GPUs")
    mp.spawn(_fsdp2_fused_probe, args=(str(tmp_path / "nccl_rendezvous"),), nprocs=2)
