from dataclasses import asdict, replace
from pathlib import Path

import pytest

from s2cs.trainer.qwen3_lora_8x5090 import (
    EightRTX5090Hardware,
    LegacyValue4kRecipe,
    LoraAdaptation,
    Qwen3LoraProfile,
    _check_model_artifact,
    _check_runtime_services,
    _find_override_collisions,
)


def _profile(tmp_path: Path, **kwargs) -> Qwen3LoraProfile:
    parquet = tmp_path / "value4k_band17.parquet"
    parquet.touch()
    return Qwen3LoraProfile(
        train_files=parquet,
        val_files=parquet,
        seal_coefficient=kwargs.pop("seal_coefficient", 0.02),
        **kwargs,
    )


def test_profile_separates_legacy_lora_and_hardware_layers(tmp_path):
    profile = _profile(tmp_path)
    profile.validate()

    assert profile.recipe == LegacyValue4kRecipe()
    assert profile.lora == LoraAdaptation()
    assert profile.hardware == EightRTX5090Hardware()
    assert profile.learning_rate == 1e-6
    assert profile.rollout_batch_size == 256
    assert profile.max_model_len == 65_536
    assert profile.recipe.historical_seal_coefficient == 0.02


def test_legacy_recipe_is_exhaustively_locked():
    assert asdict(LegacyValue4kRecipe()) == {
        "model": "Qwen/Qwen3-4B-Thinking-2507",
        "train_batch_size": 32,
        "val_batch_size": 32,
        "rollout_n": 8,
        "ppo_mini_batch_size": 32,
        "max_prompt_length": 4096,
        "max_response_length": 57344,
        "max_model_len": 65536,
        "max_turn_length": 4096,
        "max_assistant_turns": 20,
        "max_tool_response_length": 10_000_000,
        "tool_response_truncate_side": "left",
        "learning_rate": 1e-6,
        "warmup_ratio": 0.0,
        "weight_decay": 0.01,
        "total_epochs": 5,
        "save_freq": 20,
        "test_freq": -1,
        "temperature": 0.7,
        "top_p": 0.95,
        "top_k": -1,
        "historical_seal_coefficient": 0.02,
        "seal_projection_layers": 3,
    }


def test_profile_keeps_legacy_value4k_semantics(tmp_path):
    profile = _profile(tmp_path)
    overrides = profile.hydra_overrides(tmp_path, tmp_path / "checkpoints")

    assert "actor_rollout_ref.model.path=Qwen/Qwen3-4B-Thinking-2507" in overrides
    assert "data.train_batch_size=32" in overrides
    assert "data.val_batch_size=32" in overrides
    assert "data.max_prompt_length=4096" in overrides
    assert "data.max_response_length=57344" in overrides
    assert "actor_rollout_ref.rollout.max_model_len=65536" in overrides
    assert "actor_rollout_ref.rollout.n=8" in overrides
    assert "actor_rollout_ref.rollout.temperature=0.7" in overrides
    assert "actor_rollout_ref.rollout.top_p=0.95" in overrides
    assert "actor_rollout_ref.rollout.top_k=-1" in overrides
    assert "actor_rollout_ref.actor.optim.lr=1e-06" in overrides
    assert "actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.0" in overrides
    assert "actor_rollout_ref.actor.optim.weight_decay=0.01" in overrides
    assert "actor_rollout_ref.actor.use_kl_loss=false" in overrides
    assert "actor_rollout_ref.actor.clip_ratio_high=0.4" in overrides
    assert "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean" in overrides
    assert "algorithm.rollout_is=true" in overrides
    assert "algorithm.rollout_is_threshold=2.0" in overrides
    assert "actor_rollout_ref.rollout.calculate_log_probs=true" in overrides
    assert "actor_rollout_ref.rollout.multi_turn.max_assistant_turns=20" in overrides
    assert "actor_rollout_ref.rollout.multi_turn.max_tool_response_length=10000000" in overrides
    assert "actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side=left" in overrides
    assert "+actor_rollout_ref.rollout.multi_turn.max_turn_length=4096" in overrides
    assert "actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=strict" in overrides
    assert "actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent" in overrides
    assert "trainer.total_epochs=5" in overrides
    assert "trainer.save_freq=20" in overrides
    assert "trainer.test_freq=-1" in overrides


def test_staged_model_path_does_not_change_canonical_model_identity(tmp_path):
    staged = tmp_path / "models" / "qwen"
    profile = _profile(tmp_path, model_path=str(staged))
    overrides = profile.hydra_overrides(tmp_path, tmp_path / "checkpoints")

    assert profile.recipe.model == "Qwen/Qwen3-4B-Thinking-2507"
    assert profile.runtime_model_path == str(staged)
    assert f"actor_rollout_ref.model.path={staged}" in overrides


def test_staged_model_path_must_match_pinned_revision(tmp_path):
    import json

    staged = tmp_path / "models" / "qwen"
    staged.mkdir(parents=True)
    manifest = staged / ".s2cs-model-manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "repo_id": "Qwen/Qwen3-4B-Thinking-2507",
                "revision": "768f209d9ea81521153ed38c47d515654e938aea",
            }
        ),
        encoding="utf-8",
    )
    profile = _profile(tmp_path, model_path=str(staged))

    assert _check_model_artifact(profile) == []

    manifest.write_text(
        json.dumps({"repo_id": profile.recipe.model, "revision": "main"}),
        encoding="utf-8",
    )
    assert "model manifest revision differs" in _check_model_artifact(profile)[0]


def test_profile_applies_only_explicit_lora_and_eight_gpu_overlays(tmp_path):
    profile = _profile(tmp_path)
    overrides = profile.hydra_overrides(tmp_path, tmp_path / "checkpoints")

    assert "actor_rollout_ref.model.lora_rank=32" in overrides
    assert "actor_rollout_ref.model.lora_alpha=32" in overrides
    assert "actor_rollout_ref.model.target_modules=all-linear" in overrides
    assert "trainer.n_gpus_per_node=8" in overrides
    assert "actor_rollout_ref.rollout.tensor_model_parallel_size=1" in overrides
    assert "actor_rollout_ref.actor.fsdp_config.fsdp_size=2" in overrides
    assert "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=65536" in overrides
    assert "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=65536" in overrides
    assert "actor_rollout_ref.ref.log_prob_max_token_len_per_gpu=65536" in overrides
    assert "++actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer" in overrides
    assert "actor_rollout_ref.rollout.load_format=safetensors" in overrides
    assert "trainer.max_actor_ckpt_to_keep=2" in overrides


def test_offer_id_is_manifest_metadata_not_a_hydra_override(tmp_path):
    profile = _profile(
        tmp_path,
        hardware=replace(EightRTX5090Hardware(), offer_id=45_460_795),
    )

    assert profile.hardware.offer_id == 45_460_795
    assert not any("offer" in override.split("=", 1)[0] for override in profile.hydra_overrides(tmp_path, tmp_path))


def test_lora_learning_rate_override_is_explicit(tmp_path):
    profile = _profile(tmp_path, lora=LoraAdaptation(learning_rate=1e-5))
    overrides = profile.hydra_overrides(tmp_path, tmp_path / "checkpoints")

    assert profile.learning_rate == 1e-5
    assert "actor_rollout_ref.actor.optim.lr=1e-05" in overrides
    assert "reward_model.reward_manager=batch" in overrides
    assert "custom_reward_function.name=compute_score_batch" in overrides


def test_profile_rejects_hardware_budget_shorter_than_legacy_context(tmp_path):
    profile = _profile(
        tmp_path,
        hardware=replace(EightRTX5090Hardware(), actor_max_token_len_per_gpu=32_768),
    )

    with pytest.raises(ValueError, match="actor_max_token_len_per_gpu"):
        profile.validate()


def test_profile_rejects_different_train_and_val_files(tmp_path):
    train = tmp_path / "train.parquet"
    val = tmp_path / "val.parquet"
    train.touch()
    val.touch()
    profile = Qwen3LoraProfile(
        train_files=train,
        val_files=val,
        seal_coefficient=0.0,
    )

    with pytest.raises(ValueError, match="same parquet"):
        profile.validate()


def test_profile_accepts_only_historical_seal_or_no_seal(tmp_path):
    _profile(tmp_path, seal_coefficient=0.0).validate()

    with pytest.raises(ValueError, match="historical lr_seal"):
        _profile(tmp_path, seal_coefficient=0.01).validate()


def test_extra_overrides_cannot_silently_replace_profile_values(tmp_path):
    profile = _profile(tmp_path)
    canonical = profile.hydra_overrides(tmp_path, tmp_path / "checkpoints")

    assert _find_override_collisions(
        canonical,
        [
            "trainer.total_training_steps=2",
            "trainer.total_epochs=3",
            "actor_rollout_ref.actor.optim.lr=5e-6",
        ],
    ) == [
        "actor_rollout_ref.actor.optim.lr",
        "trainer.total_epochs",
    ]


def test_wandb_logger_requires_noninteractive_auth(tmp_path, monkeypatch):
    for key in (
        "S2CS_MILVUS_URI",
        "S2CS_PAPERS_DB",
        "S2CS_EDGES_PATH",
        "S2CS_MODEL",
        "S2CS_EMBED_URL",
        "JUDGE_BASE_URL",
        "JUDGE_MODEL",
        "JUDGE_API_KEY",
    ):
        monkeypatch.setenv(key, "placeholder")
    monkeypatch.setenv("JUDGE_MODEL", "openai/gpt-oss-120b")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    monkeypatch.delenv("WANDB_MODE", raising=False)

    errors = _check_runtime_services(tmp_path, 8, ("console", "wandb"))
    assert any("WANDB_API_KEY" in error for error in errors)

    monkeypatch.setenv("WANDB_MODE", "offline")
    assert not any(
        "WANDB_API_KEY" in error
        for error in _check_runtime_services(tmp_path, 8, ("console", "wandb"))
    )
