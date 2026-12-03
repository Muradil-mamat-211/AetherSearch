from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from agentic_rl.config import ConfigError, load_config, validate_config
from agentic_rl.runtime.verl_config import build_verl_config, effective_rollout_topology
from agentic_rl.topology import TopologyPlan


ROOT = Path(__file__).resolve().parents[1]


def test_public_recipe_is_u0_mica_and_full_eval() -> None:
    recipe_path = ROOT / "recipes" / "rl" / "train_5x48gb.yaml"
    recipe = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    config = load_config(recipe_path)
    assert recipe["extends"] == (
        "../../configs/formal_train_answer_only_ragen2_paper_mica_ig_v1.yaml"
    )
    assert config["formal"]["fresh_start_required"] is True
    assert config["formal"]["resume_from_successful_update"] == 0
    assert config["formal"]["total_successful_updates"] is None
    assert config["training"]["total_successful_updates"] == 500
    assert config["advantage"]["search_task_mode"] == (
        "answer_only_ragen2_mica_ig_v1_singleton_outcome"
    )
    assert config["selection"]["mode"] == (
        "answer_outcome_only_ragen2_paper_variance_top_p"
    )
    assert config["selection"]["health_gate_active_for_selection"] is False
    assert config["selection"]["scale_active_for_selection"] is False
    assert config["rollout"]["max_num_seqs"] == 64
    assert config["rollout"]["gpu_memory_utilization"] == 0.48
    assert config["formal_schedule"]["learner_micro_batch_size"] == 6
    assert config["evaluation"]["expected_manifest_sha256"] == (
        "7e0ce6c65b056788c049811b2c2a7a525e205be2359184a5be5183ce6db86d74"
    )
    assert config["evaluation"]["manifest_mode"] == "full_validation"
    assert config["evaluation"]["expected_row_count"] == 1400
    assets = yaml.safe_load(
        (ROOT / "configs" / "assets" / "aethersearch_release_v1.yaml").read_text()
    )["assets"]["validation"]
    assert assets["source"]["repo_id"] == "muradil211/AetherSearch_Eval_1400"
    assert assets["source"]["file"] == "eval_1400.jsonl"
    assert assets["sha256"] == config["evaluation"]["expected_validation_sha256"]
    assert assets["manifest_sha256"] == (
        config["evaluation"]["expected_manifest_sha256"]
    )
    assert assets["expected_row_count"] == (
        config["evaluation"]["expected_row_count"]
    )
    assert assets["expected_source_counts"] == (
        config["evaluation"]["expected_source_counts"]
    )
    assert config["formal_schedule"]["fixed_eval_every_successful_updates"] == 20
    assert config["formal_schedule"]["checkpoint_every_successful_updates"] == 20
    assert config["evaluation"]["do_sample"] is False
    assert config["evaluation"]["temperature"] == 0.0
    assert config["evaluation"]["sampling_top_p"] == 1.0


def test_public_recipe_maps_five_devices_and_full_top_p_to_verl() -> None:
    config = load_config(ROOT / "recipes" / "rl" / "train_5x48gb.yaml")
    plan = TopologyPlan.from_config(config)
    assert plan.total_physical_gpus == 5
    assert plan.retriever_physical_gpu == plan.eval_physical_gpu == 0
    assert plan.rl_physical_gpus == (1, 2, 3, 4)
    assert config["qualification"]["mode"] == "portable"
    assert config["rollout"]["sampling_top_p"] == config["rollout"]["top_p"] == 1.0
    assert config["formal_schedule"]["sampling_top_p_approval"] == 1.0
    assert config["runtime_smoke_schedule"]["sampling_top_p_approval"] == 1.0
    assert config["selection"]["top_p_mass"] == 0.90

    verl = build_verl_config(config, require_optimizer=False)
    assert verl.actor_rollout_ref.rollout.top_p == 1.0
    assert effective_rollout_topology(verl) == {
        "worker_world_size": 4,
        "per_replica_world_size": 1,
        "replica_count": 4,
        "aggregate_data_parallel_size": 4,
        "tensor_parallel_size": 1,
    }


@pytest.mark.parametrize(
    ("section", "field"),
    (("rollout", "top_p"), ("formal_schedule", "sampling_top_p_approval")),
)
def test_public_recipe_rejects_inconsistent_rollout_top_p(section: str, field: str) -> None:
    config = load_config(ROOT / "recipes" / "rl" / "train_5x48gb.yaml")
    config[section][field] = 0.95

    with pytest.raises(ConfigError, match=field):
        validate_config(config)


def test_isolated_formal_entry_is_fresh_and_uses_mica_preflight() -> None:
    launcher = (ROOT / "scripts" / "train_rl.sh").read_text()
    supervisor = (ROOT / "scripts" / "_run_runtime_job.sh").read_text()
    assert "recipes/rl/train_5x48gb.yaml" in launcher
    assert "preflight_mica_formal.py" in launcher
    assert "fresh_formal_sc" not in launcher
    assert "unset AGENTIC_RL_RESUME_CHECKPOINT" in supervisor
    assert '"${STAGE}" == "PILOT20" || "${STAGE}" == "FORMAL"' in supervisor
