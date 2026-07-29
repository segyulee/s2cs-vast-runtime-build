from pathlib import Path

import pytest
from hydra import compose, initialize_config_dir

from s2cs.trainer.qwen3_lora_4xpro6000 import (
    _PACKAGE_CONTRACT,
    FourRTXPRO6000Hardware,
    build_parser,
    check_package_contract,
    check_production_environment,
    prepare_environment,
    validate_profile,
)
from s2cs.trainer.qwen3_lora_8x5090 import LegacyValue4kRecipe, LoraAdaptation, Qwen3LoraProfile


def _profile(tmp_path: Path, **kwargs) -> Qwen3LoraProfile:
    parquet = tmp_path / "value4k_band17.parquet"
    parquet.touch()
    return Qwen3LoraProfile(
        train_files=parquet,
        val_files=parquet,
        seal_coefficient=kwargs.pop("seal_coefficient", 0.0),
        experiment_name=kwargs.pop("experiment_name", "value4k-band17-lora-noseal-4xpro6000-test"),
        hardware=kwargs.pop("hardware", FourRTXPRO6000Hardware()),
        **kwargs,
    )


def test_four_gpu_profile_keeps_canonical_semantics(tmp_path: Path):
    profile = _profile(tmp_path)
    validate_profile(profile)
    overrides = profile.hydra_overrides(tmp_path, tmp_path / "checkpoints")

    assert profile.recipe == LegacyValue4kRecipe()
    assert profile.lora == LoraAdaptation()
    assert profile.hardware.num_gpus == 4
    assert profile.hardware.fsdp_size == 2
    assert profile.hardware.offer_id == 28_705_524
    assert profile.rollout_batch_size == 256
    assert "trainer.n_gpus_per_node=4" in overrides
    assert "actor_rollout_ref.rollout.n=8" in overrides
    assert "data.train_batch_size=32" in overrides
    assert "actor_rollout_ref.actor.ppo_mini_batch_size=32" in overrides
    assert "actor_rollout_ref.rollout.max_model_len=65536" in overrides
    assert "actor_rollout_ref.actor.fsdp_config.fsdp_size=2" in overrides


def test_four_gpu_profile_enforces_noseal_name_and_coefficient(tmp_path: Path):
    with pytest.raises(ValueError, match="no-SEAL"):
        validate_profile(_profile(tmp_path, seal_coefficient=0.02))

    with pytest.raises(ValueError, match="must contain 'noseal'"):
        validate_profile(_profile(tmp_path, experiment_name="value4k-4xpro6000"))


def test_four_gpu_profile_rejects_invalid_fsdp_topology(tmp_path: Path):
    profile = _profile(tmp_path, hardware=FourRTXPRO6000Hardware(fsdp_size=8))

    with pytest.raises(ValueError, match="requires fsdp_size=2"):
        validate_profile(profile)


def test_four_gpu_profile_rejects_any_canonical_recipe_or_lora_change(tmp_path: Path):
    with pytest.raises(ValueError, match="LegacyValue4kRecipe"):
        validate_profile(_profile(tmp_path, recipe=LegacyValue4kRecipe(train_batch_size=16)))

    with pytest.raises(ValueError, match="LoRA rank/alpha"):
        validate_profile(_profile(tmp_path, lora=LoraAdaptation(rank=16)))


def test_allocator_environment_is_memory_saver_compatible(tmp_path: Path, monkeypatch):
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    monkeypatch.setenv("PYTORCH_ALLOC_CONF", "expandable_segments:True")

    env = prepare_environment(tmp_path, tmp_path / "run", "0,1,2,3", 0.0, 3)

    assert "PYTORCH_CUDA_ALLOC_CONF" not in env
    assert "PYTORCH_ALLOC_CONF" not in env
    assert env["S2CS_DISABLE_EXPANDABLE_SEGMENTS"] == "1"
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert env["JUDGE_API_KEY"] == "s2cs-local-proxy"


def test_production_environment_requires_local_proxy_and_blocks_openrouter_embedding():
    valid = {
        "JUDGE_BASE_URL": "http://127.0.0.1:8010/v1",
        "JUDGE_API_KEY": "s2cs-local-proxy",
        "S2CS_EMBED_URL": "http://127.0.0.1:8000",
    }
    assert check_production_environment(valid) == []

    invalid = {
        **valid,
        "JUDGE_API_KEY": "actual-looking-secret",
        "S2CS_EMBED_OPENAI_URL": "https://openrouter.ai/api/v1",
        "S2CS_EMBED_OPENAI_KEY": "secret",
    }
    errors = check_production_environment(invalid)
    assert any("S2CS_EMBED_OPENAI_URL is forbidden" in error for error in errors)
    assert any("S2CS_EMBED_OPENAI_KEY is forbidden" in error for error in errors)
    assert any("non-secret proxy dummy" in error for error in errors)


def test_four_gpu_parser_defaults_are_explicit():
    args = build_parser().parse_args(["--seal-coef", "0.0"])

    assert args.gpus == "0,1,2,3"
    assert args.offer_id == 28_705_524
    assert args.experiment_name == "value4k-band17-lora-noseal-4xpro6000-v1"


def test_package_contract_reports_version_drift(monkeypatch):
    monkeypatch.setattr(
        "s2cs.trainer.qwen3_lora_4xpro6000.version",
        lambda package: "0.0.0" if package == "peft" else _PACKAGE_CONTRACT[package],
    )

    assert check_package_contract() == ["peft version is 0.0.0; expected 0.17.1"]


def test_canonical_hydra_config_composes_outside_vendor_cwd(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    repo_root = Path(__file__).resolve().parents[2]
    config_dir = repo_root / "src/s2cs/trainer/vendor/verl_patched/examples/sglang_multiturn/config"
    assert config_dir.is_dir(), "run src/s2cs/trainer/vendor_setup.sh first"

    monkeypatch.chdir(tmp_path)
    with initialize_config_dir(version_base=None, config_dir=str(config_dir)):
        config = compose(config_name="google_search_browse_multiturn_grpo")

    assert config.data.train_batch_size == 512
    assert config.actor_rollout_ref.actor.strategy == "fsdp"
    assert config.actor_rollout_ref.model.path == "~/models/deepseek-llm-7b-chat"
    assert config.actor_rollout_ref.rollout.name == "sglang_async"
    assert config.critic.strategy == "fsdp"
