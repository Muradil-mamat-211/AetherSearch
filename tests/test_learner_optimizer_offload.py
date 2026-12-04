from __future__ import annotations

import json
import os
from datetime import timedelta
from functools import partial
from inspect import signature
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import distributed as dist
from torch import multiprocessing as mp
from torch.distributed import checkpoint as dcp
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.tensor import DTensor, Shard

from agentic_rl.runtime.fsdp_worker import StrictOnPolicyFSDP2Worker


def _make_worker(mesh, *, offload):
    torch.manual_seed(16)
    model = torch.nn.Linear(4, 6, bias=False)
    device = torch.device(mesh.device_type)
    weight = model.weight.detach()
    local_weight = weight.chunk(mesh.size())[dist.get_rank()].contiguous().to(device)
    model.weight = torch.nn.Parameter(
        DTensor.from_local(
            local_weight, mesh, [Shard(0)], shape=weight.shape, stride=weight.stride()
        )
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    return SimpleNamespace(
        config=SimpleNamespace(
            actor=SimpleNamespace(
                fsdp_config=SimpleNamespace(optimizer_offload=offload)
            )
        ),
        actor_module_fsdp=model,
        actor_optimizer=optimizer,
        actor_lr_scheduler=torch.optim.lr_scheduler.StepLR(optimizer, step_size=1),
        torch_random_states=torch.get_rng_state(),
        gen_random_states=torch.get_rng_state(),
        rank=dist.get_rank(),
    )


def _strict_step(worker, gradient):
    worker._zero_grad_calls = 0
    worker._backward_calls = 1
    worker._optimizer_steps = 0
    worker._scheduler_steps = 0
    worker._attempt_optimizer_committed = False
    StrictOnPolicyFSDP2Worker.strict_zero_grad(worker)
    weight = worker.actor_module_fsdp.weight
    weight.grad = torch.full_like(weight, gradient)
    StrictOnPolicyFSDP2Worker.strict_optimizer_step(worker)
    StrictOnPolicyFSDP2Worker.strict_scheduler_step(worker)
    assert worker._optimizer_steps == worker._scheduler_steps == 1
    assert worker._attempt_optimizer_committed


def _check_moments(worker, expected_step):
    weight = worker.actor_module_fsdp.weight
    state = worker.actor_optimizer.state[weight]
    assert int(state["step"].item()) == expected_step
    for name in ("exp_avg", "exp_avg_sq"):
        moment = state[name]
        assert isinstance(moment, DTensor)
        assert moment.device_mesh == weight.device_mesh
        assert moment.placements == weight.placements
        assert moment.to_local().device.type == "cpu"
        assert moment.to_local().shape == weight.to_local().shape


def _roundtrip_on_rank(rank, world_size, device_type, rendezvous, checkpoint):
    if device_type == "cuda":
        torch.cuda.set_device(rank)
        backend = "nccl"
        transport = {"init_method": Path(rendezvous).as_uri()}
    else:
        from torch.testing._internal.distributed.fake_pg import FakeStore

        # A single rank exercises the real DTensor optimizer and DCP without
        # opening Gloo sockets in CPU-only test sandboxes.
        backend = "fake"
        transport = {"store": FakeStore()}
    dist.init_process_group(
        backend,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
        **transport,
    )
    try:
        mesh = init_device_mesh(device_type, (world_size,))
        baseline = _make_worker(mesh, offload=False)
        offloaded = _make_worker(mesh, offload=True)
        restored = _make_worker(mesh, offload=True)
        torch.testing.assert_close(
            baseline.actor_module_fsdp.weight.to_local(),
            offloaded.actor_module_fsdp.weight.to_local(),
            rtol=0,
            atol=0,
        )
        _strict_step(baseline, 0.3)
        _strict_step(offloaded, 0.3)
        _check_moments(offloaded, 1)
        committed_digest = StrictOnPolicyFSDP2Worker.local_optimizer_scheduler_digest(
            offloaded
        )
        with pytest.MonkeyPatch.context() as patch:
            if device_type == "cpu":
                # The fake CPU group has no transport for DCP's object collectives.
                patch.setattr(dcp, "save", partial(dcp.save, no_dist=True))
                patch.setattr(dcp, "load", partial(dcp.load, no_dist=True))
                patch.setattr(torch.cuda, "current_device", lambda: 0)
                patch.setattr(torch.cuda, "get_rng_state", lambda *_: torch.get_rng_state())
                patch.setattr(torch.cuda, "set_rng_state", lambda *_: None)
            StrictOnPolicyFSDP2Worker.save_distributed_training_state(offloaded, checkpoint)
            dist.barrier()
            StrictOnPolicyFSDP2Worker.load_distributed_training_state(restored, checkpoint)
        assert restored._restored_checkpoint_step == 1
        _check_moments(restored, 1)
        assert StrictOnPolicyFSDP2Worker.local_optimizer_scheduler_digest(restored) == committed_digest

        for worker in (baseline, offloaded, restored):
            _strict_step(worker, -0.2)
        baseline_weight = baseline.actor_module_fsdp.weight.to_local()
        baseline_digest = StrictOnPolicyFSDP2Worker.local_optimizer_scheduler_digest(
            baseline
        )
        for worker in (offloaded, restored):
            _check_moments(worker, 2)
            torch.testing.assert_close(
                worker.actor_module_fsdp.weight.to_local(), baseline_weight, rtol=0, atol=0
            )
            assert StrictOnPolicyFSDP2Worker.local_optimizer_scheduler_digest(worker) == baseline_digest
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("device_type", ("cpu", "cuda"))
def test_offloaded_adamw_survives_sharded_checkpoint_roundtrip(tmp_path, device_type):
    if device_type == "cpu" and "no_dist" not in signature(dcp.save).parameters:
        pytest.skip("Socket-free DCP verification requires PyTorch 2.8")
    if device_type == "cuda" and (
        os.environ.get("AETHERSEARCH_NO_GPU") == "1" or torch.cuda.device_count() < 2
    ):
        pytest.skip("CUDA offload verification requires two GPUs")
    world_size = 2 if device_type == "cuda" else 1
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (checkpoint / "metadata.json").write_text(
        json.dumps({"fsdp_world_size": world_size, "successful_update_step": 1}),
        encoding="utf-8",
    )
    mp.spawn(
        _roundtrip_on_rank,
        args=(world_size, device_type, str(tmp_path / "rendezvous"), str(checkpoint)),
        nprocs=world_size,
        join=True,
    )


def test_migration_failure_after_step_preserves_commit_boundary(monkeypatch):
    from agentic_rl.runtime import fsdp_worker

    events = []

    def move(_optimizer, *, to_cpu):
        events.append("offload" if to_cpu else "load")
        if to_cpu:
            raise RuntimeError("optimizer state transfer failed")

    monkeypatch.setattr(fsdp_worker, "_move_adamw_moments", move)
    worker = SimpleNamespace(
        config=SimpleNamespace(
            actor=SimpleNamespace(fsdp_config=SimpleNamespace(optimizer_offload=True))
        ),
        actor_optimizer=SimpleNamespace(step=lambda: events.append("step")),
        _zero_grad_calls=1,
        _backward_calls=1,
        _optimizer_steps=0,
        _attempt_optimizer_committed=False,
    )
    with pytest.raises(RuntimeError, match="optimizer state transfer failed"):
        StrictOnPolicyFSDP2Worker.strict_optimizer_step(worker)
    assert events == ["load", "step", "offload"]
    assert worker._optimizer_steps == 1
    assert worker._attempt_optimizer_committed
    with pytest.raises(RuntimeError, match="may execute only once"):
        StrictOnPolicyFSDP2Worker.strict_optimizer_step(worker)
