"""Launch the legacy value4k recipe with LoRA on eight RTX 5090s.

The configuration is intentionally split into three layers:

* :class:`LegacyValue4kRecipe` contains experiment semantics recovered from the
  original ``value4k_band17_lr_seal`` launcher.  GPU type must not change these.
* :class:`LoraAdaptation` is the explicit full-tuning -> LoRA experiment change.
* :class:`EightRTX5090Hardware` contains only placement, memory, and throughput
  knobs tuned for Vast.ai offer 45028032's eight 32 GiB Blackwell GPUs.

Extra ``key=value`` arguments given after ``--`` are appended last. Generated
profile keys are protected unless a diagnostic run explicitly opts out of that
guard; all extras are recorded in the launch manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Sequence

from dotenv import load_dotenv

_NATIVE_CONTEXT_LENGTH = 262_144
_MIN_GPU_MEMORY_GIB = 29.0
_CANONICAL_JSONL = Path("data/qa/trainer_value4k_band.jsonl")
_CANONICAL_PARQUET = Path("data/trajectories/verl/value4k_band17.parquet")
_CANONICAL_JSONL_SHA256 = "4f73bb307c8bf6c47953c5a39caa4aa60243c0b24376db9249260031fb02deb0"
_CANONICAL_PARQUET_SHA256 = "c716e9434eac18596ce87c90f09aeaa75d4160d29e29096043675fe380b2b46b"
_CANONICAL_ROWS = 1_613
_CANONICAL_HF_DATASET = "trillionlabs/sim-scholar-qa-archive"
_CANONICAL_HF_REVISION = "e3228efbacef6823e04cc22fd5c766f788485100"
_QWEN_MODEL_REVISION = "768f209d9ea81521153ed38c47d515654e938aea"
_CANONICAL_TOOLS = {
    "search_papers",
    "search_snippets",
    "paper_info",
    "read_paper",
    "find_in_paper",
    "list_references",
    "list_citations",
    "find_similar",
    "submit_answer",
}


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class LegacyValue4kRecipe:
    """Semantic constants from the original Qwen value4k training run."""

    model: str = "Qwen/Qwen3-4B-Thinking-2507"
    train_batch_size: int = 32
    val_batch_size: int = 32
    rollout_n: int = 8
    ppo_mini_batch_size: int = 32
    max_prompt_length: int = 4_096
    max_response_length: int = 57_344
    max_model_len: int = 65_536
    max_turn_length: int = 4_096
    max_assistant_turns: int = 20
    max_tool_response_length: int = 10_000_000
    tool_response_truncate_side: str = "left"
    learning_rate: float = 1e-6
    warmup_ratio: float = 0.0
    weight_decay: float = 0.01
    total_epochs: int = 5
    save_freq: int = 20
    test_freq: int = -1
    temperature: float = 0.7
    top_p: float = 0.95
    top_k: int = -1
    historical_seal_coefficient: float = 0.02
    seal_projection_layers: int = 3


@dataclass(frozen=True)
class LoraAdaptation:
    """The deliberate algorithmic deviation from the full-parameter legacy run."""

    rank: int = 32
    alpha: int = 32
    target_modules: str = "all-linear"
    learning_rate: float | None = None


@dataclass(frozen=True)
class EightRTX5090Hardware:
    """Hardware-only overlay for Vast.ai offer 45028032."""

    offer_id: int = 45_028_032
    num_gpus: int = 8
    fsdp_size: int = 2
    actor_max_token_len_per_gpu: int = 65_536
    rollout_log_prob_max_token_len_per_gpu: int = 65_536
    ref_log_prob_max_token_len_per_gpu: int = 65_536
    rollout_gpu_memory_utilization: float = 0.50
    rollout_max_num_seqs: int = 64
    rollout_max_num_batched_tokens: int = 32_768
    agent_workers: int = 32
    use_shm: bool = True
    max_actor_checkpoints: int = 2


@dataclass(frozen=True)
class Qwen3LoraProfile:
    train_files: Path
    val_files: Path
    seal_coefficient: float
    model_path: str | None = None
    experiment_name: str = "value4k_band17_qwen3_4b_lora_8x5090"
    project_name: str = "trainer_verl_value4k"
    logger: tuple[str, ...] = ("console", "wandb")
    recipe: LegacyValue4kRecipe = field(default_factory=LegacyValue4kRecipe)
    lora: LoraAdaptation = field(default_factory=LoraAdaptation)
    hardware: EightRTX5090Hardware = field(default_factory=EightRTX5090Hardware)

    @property
    def max_model_len(self) -> int:
        return self.recipe.max_model_len

    @property
    def rollout_batch_size(self) -> int:
        return self.recipe.train_batch_size * self.recipe.rollout_n

    @property
    def learning_rate(self) -> float:
        if self.lora.learning_rate is not None:
            return self.lora.learning_rate
        return self.recipe.learning_rate

    @property
    def runtime_model_path(self) -> str:
        """Return a staged snapshot path without changing the canonical model identity."""
        return self.model_path or self.recipe.model

    def validate(self) -> None:
        errors: list[str] = []
        recipe = self.recipe
        lora = self.lora
        hardware = self.hardware
        if hardware.num_gpus != 8:
            errors.append("this profile requires exactly eight GPUs")
        if hardware.offer_id <= 0:
            errors.append("offer_id must be a positive Vast offer identifier")
        if hardware.fsdp_size <= 0 or hardware.num_gpus % hardware.fsdp_size:
            errors.append("fsdp_size must be a positive divisor of num_gpus")
        if recipe.rollout_n < 2:
            errors.append("GRPO requires at least two rollouts per prompt")
        if recipe.train_batch_size <= 0 or recipe.train_batch_size % hardware.num_gpus:
            errors.append("train_batch_size must be positive and divisible by num_gpus")
        if recipe.ppo_mini_batch_size <= 0 or self.rollout_batch_size % recipe.ppo_mini_batch_size:
            errors.append("ppo_mini_batch_size must divide train_batch_size * rollout_n")
        if recipe.max_prompt_length + recipe.max_response_length > recipe.max_model_len:
            errors.append("prompt + response length exceeds the configured rollout context")
        if recipe.max_model_len > _NATIVE_CONTEXT_LENGTH:
            errors.append(
                f"rollout context ({recipe.max_model_len}) exceeds Qwen3's "
                f"native {_NATIVE_CONTEXT_LENGTH}-token context"
            )
        token_budgets = {
            "actor_max_token_len_per_gpu": hardware.actor_max_token_len_per_gpu,
            "rollout_log_prob_max_token_len_per_gpu": hardware.rollout_log_prob_max_token_len_per_gpu,
            "ref_log_prob_max_token_len_per_gpu": hardware.ref_log_prob_max_token_len_per_gpu,
        }
        for name, value in token_budgets.items():
            if value < recipe.max_model_len:
                errors.append(f"{name} must fit at least one maximum-length trajectory")
        if not 0.1 <= hardware.rollout_gpu_memory_utilization <= 0.9:
            errors.append("rollout_gpu_memory_utilization must be between 0.1 and 0.9")
        if lora.rank <= 0 or lora.alpha <= 0:
            errors.append("LoRA rank and alpha must be positive")
        if recipe.max_assistant_turns <= 0:
            errors.append("max_assistant_turns must be positive")
        if self.seal_coefficient not in (0.0, recipe.historical_seal_coefficient):
            errors.append(
                "seal_coefficient must be 0.02 for the historical lr_seal recipe or 0.0 for the no-SEAL ablation"
            )
        if self.train_files.resolve() != self.val_files.resolve():
            errors.append("the canonical value4k reproduction uses the same parquet for train_files and val_files")
        if not self.train_files.is_file():
            errors.append(f"training parquet does not exist: {self.train_files}")
        if not self.val_files.is_file():
            errors.append(f"validation parquet does not exist: {self.val_files}")
        if errors:
            raise ValueError("\n".join(f"- {error}" for error in errors))

    def hydra_overrides(self, root: Path, checkpoint_dir: Path) -> list[str]:
        """Return legacy semantics plus the explicit LoRA and 5090 overlays."""
        tool_config = root / "configs" / "trainer" / "tool_config.yaml"
        reward_file = root / "src" / "s2cs" / "trainer" / "reward" / "s2cs_reward.py"
        logger_value = ",".join(self.logger)
        recipe = self.recipe
        lora = self.lora
        hardware = self.hardware
        use_shm = str(hardware.use_shm).lower()

        return [
            # Legacy GRPO, TIS, SEAL-compatible reward contract.
            "algorithm.adv_estimator=grpo",
            "algorithm.norm_adv_by_std_in_grpo=true",
            "algorithm.use_kl_in_reward=false",
            "algorithm.rollout_is=true",
            "algorithm.rollout_is_threshold=2.0",
            "algorithm.rollout_is_threshold_lower=null",
            "algorithm.rollout_is_level=token",
            "algorithm.rollout_is_mode=truncate",
            "algorithm.rollout_is_veto_threshold=0.0001",
            "critic.enable=false",
            "reward_model.enable=false",
            "reward_model.reward_manager=batch",
            f"custom_reward_function.path={reward_file}",
            "custom_reward_function.name=compute_score_batch",
            # Canonical value4k data and the recovered context contract.
            f"data.train_files={self.train_files}",
            f"data.val_files={self.val_files}",
            f"data.train_batch_size={recipe.train_batch_size}",
            f"data.val_batch_size={recipe.val_batch_size}",
            f"data.max_prompt_length={recipe.max_prompt_length}",
            f"data.max_response_length={recipe.max_response_length}",
            "data.filter_overlong_prompts=true",
            "data.truncation=error",
            "data.return_raw_chat=true",
            "data.shuffle=true",
            # The only algorithmic adaptation: train all linear layers through LoRA.
            f"actor_rollout_ref.model.path={self.runtime_model_path}",
            f"actor_rollout_ref.model.use_shm={use_shm}",
            "actor_rollout_ref.model.use_remove_padding=true",
            "actor_rollout_ref.model.use_fused_kernels=true",
            "actor_rollout_ref.model.enable_gradient_checkpointing=true",
            "actor_rollout_ref.model.enable_activation_offload=false",
            f"actor_rollout_ref.model.lora_rank={lora.rank}",
            f"actor_rollout_ref.model.lora_alpha={lora.alpha}",
            f"actor_rollout_ref.model.target_modules={lora.target_modules}",
            f"actor_rollout_ref.actor.optim.lr={self.learning_rate}",
            f"actor_rollout_ref.actor.optim.lr_warmup_steps_ratio={recipe.warmup_ratio}",
            f"actor_rollout_ref.actor.optim.weight_decay={recipe.weight_decay}",
            "actor_rollout_ref.actor.optim.lr_scheduler_type=constant",
            f"actor_rollout_ref.actor.ppo_mini_batch_size={recipe.ppo_mini_batch_size}",
            "actor_rollout_ref.actor.ppo_epochs=1",
            "actor_rollout_ref.actor.shuffle=false",
            "actor_rollout_ref.actor.use_dynamic_bsz=true",
            (f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={hardware.actor_max_token_len_per_gpu}"),
            "actor_rollout_ref.actor.use_kl_loss=false",
            "actor_rollout_ref.actor.kl_loss_coef=0.001",
            "actor_rollout_ref.actor.kl_loss_type=low_var_kl",
            "actor_rollout_ref.actor.entropy_coeff=0",
            "actor_rollout_ref.actor.clip_ratio=0.2",
            "actor_rollout_ref.actor.clip_ratio_low=0.2",
            "actor_rollout_ref.actor.clip_ratio_high=0.4",
            "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-mean",
            "actor_rollout_ref.actor.grad_clip=1.0",
            "actor_rollout_ref.actor.ulysses_sequence_parallel_size=1",
            "actor_rollout_ref.actor.checkpoint.save_contents=[model,optimizer,extra]",
            # Eight-5090 placement and dynamic-batch memory limits.
            f"actor_rollout_ref.actor.fsdp_config.fsdp_size={hardware.fsdp_size}",
            "actor_rollout_ref.actor.fsdp_config.param_offload=false",
            "actor_rollout_ref.actor.fsdp_config.optimizer_offload=false",
            "actor_rollout_ref.actor.fsdp_config.forward_prefetch=false",
            "actor_rollout_ref.actor.fsdp_config.use_zero2=false",
            "actor_rollout_ref.rollout.log_prob_use_dynamic_bsz=true",
            (
                "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="
                f"{hardware.rollout_log_prob_max_token_len_per_gpu}"
            ),
            "actor_rollout_ref.ref.log_prob_use_dynamic_bsz=true",
            (f"actor_rollout_ref.ref.log_prob_max_token_len_per_gpu={hardware.ref_log_prob_max_token_len_per_gpu}"),
            f"actor_rollout_ref.ref.fsdp_config.fsdp_size={hardware.fsdp_size}",
            "actor_rollout_ref.ref.fsdp_config.param_offload=false",
            "actor_rollout_ref.rollout.name=sglang",
            "actor_rollout_ref.rollout.mode=async",
            "actor_rollout_ref.rollout.dtype=bfloat16",
            "actor_rollout_ref.rollout.tensor_model_parallel_size=1",
            "actor_rollout_ref.rollout.data_parallel_size=1",
            (f"actor_rollout_ref.rollout.gpu_memory_utilization={hardware.rollout_gpu_memory_utilization}"),
            f"actor_rollout_ref.rollout.max_model_len={recipe.max_model_len}",
            f"actor_rollout_ref.rollout.max_num_seqs={hardware.rollout_max_num_seqs}",
            (f"actor_rollout_ref.rollout.max_num_batched_tokens={hardware.rollout_max_num_batched_tokens}"),
            # SGLang cannot consume native LoRA deltas in this verl revision.
            # Load the pinned base snapshot once, then sync merged adapted weights.
            "actor_rollout_ref.rollout.load_format=safetensors",
            "actor_rollout_ref.rollout.enforce_eager=false",
            "actor_rollout_ref.rollout.free_cache_engine=true",
            "actor_rollout_ref.rollout.multi_stage_wake_up=false",
            "actor_rollout_ref.rollout.enable_chunked_prefill=true",
            "actor_rollout_ref.rollout.enable_prefix_caching=true",
            "++actor_rollout_ref.rollout.engine_kwargs.sglang.attention_backend=flashinfer",
            f"actor_rollout_ref.rollout.temperature={recipe.temperature}",
            f"actor_rollout_ref.rollout.top_p={recipe.top_p}",
            f"actor_rollout_ref.rollout.top_k={recipe.top_k}",
            f"actor_rollout_ref.rollout.n={recipe.rollout_n}",
            "actor_rollout_ref.rollout.calculate_log_probs=true",
            # Recovered multi-turn tool-agent contract.
            "actor_rollout_ref.rollout.multi_turn.enable=true",
            f"actor_rollout_ref.rollout.multi_turn.tool_config_path={tool_config}",
            "actor_rollout_ref.rollout.multi_turn.format=hermes",
            (f"actor_rollout_ref.rollout.multi_turn.max_assistant_turns={recipe.max_assistant_turns}"),
            "actor_rollout_ref.rollout.multi_turn.max_parallel_calls=1",
            (f"actor_rollout_ref.rollout.multi_turn.max_tool_response_length={recipe.max_tool_response_length}"),
            (f"actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side={recipe.tool_response_truncate_side}"),
            f"+actor_rollout_ref.rollout.multi_turn.max_turn_length={recipe.max_turn_length}",
            "actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode=strict",
            f"actor_rollout_ref.rollout.agent.num_workers={hardware.agent_workers}",
            "actor_rollout_ref.rollout.agent.default_agent_loop=tool_agent",
            # Legacy lifecycle; only local retention is a Vast storage overlay.
            "trainer.nnodes=1",
            f"trainer.n_gpus_per_node={hardware.num_gpus}",
            "trainer.balance_batch=true",
            "trainer.critic_warmup=0",
            "trainer.val_before_train=false",
            f"trainer.total_epochs={recipe.total_epochs}",
            f"trainer.save_freq={recipe.save_freq}",
            f"trainer.test_freq={recipe.test_freq}",
            "trainer.resume_mode=auto",
            f"trainer.max_actor_ckpt_to_keep={hardware.max_actor_checkpoints}",
            f"trainer.default_local_dir={checkpoint_dir}",
            f"trainer.project_name={self.project_name}",
            f"trainer.experiment_name={self.experiment_name}",
            f"trainer.logger=[{logger_value}]",
        ]


def _visible_gpu_ids(value: str) -> list[str]:
    ids = [item.strip() for item in value.split(",") if item.strip()]
    if len(ids) != len(set(ids)):
        raise ValueError(f"CUDA device list contains duplicates: {value}")
    return ids


def _check_hardware(expected_gpus: int, use_shm: bool) -> list[str]:
    errors: list[str] = []
    warnings: list[str] = []
    try:
        import torch
    except ImportError:
        return ["PyTorch is not installed; run `uv sync --group dev --group trainer` first"]

    if not torch.cuda.is_available():
        errors.append("CUDA is not available to PyTorch")
    elif torch.cuda.device_count() != expected_gpus:
        errors.append(f"expected {expected_gpus} visible GPUs, found {torch.cuda.device_count()}")
    else:
        for index in range(expected_gpus):
            props = torch.cuda.get_device_properties(index)
            memory_gib = props.total_memory / 2**30
            if memory_gib < _MIN_GPU_MEMORY_GIB:
                errors.append(
                    f"cuda:{index} ({props.name}) has {memory_gib:.1f} GiB; "
                    f"at least {_MIN_GPU_MEMORY_GIB:.0f} GiB is required"
                )
            if "5090" not in props.name:
                warnings.append(f"cuda:{index} is {props.name}, not an RTX 5090; the profile is still usable")

    if use_shm:
        shm = Path("/dev/shm")
        if not shm.is_dir():
            errors.append("/dev/shm is unavailable; pass --no-use-shm")
        else:
            free_gib = shutil.disk_usage(shm).free / 2**30
            if free_gib < 10:
                errors.append(
                    f"/dev/shm has only {free_gib:.1f} GiB free; provide at least 10 GiB or pass --no-use-shm"
                )

    for warning in warnings:
        print(f"warning: {warning}", file=sys.stderr)
    return errors


def _check_packages() -> list[str]:
    missing = []
    for module in ("verl", "sglang", "peft", "transformers", "flash_attn", "flashinfer"):
        if importlib.util.find_spec(module) is None:
            missing.append(module)
    if missing:
        return [
            "missing trainer modules: " + ", ".join(missing) + "; run trainer sync and src/s2cs/trainer/vendor_setup.sh"
        ]

    errors = []
    try:
        transformers_version = tuple(int(part) for part in version("transformers").split(".")[:2])
        if transformers_version < (4, 51):
            errors.append("transformers>=4.51 is required for Qwen3")
    except (PackageNotFoundError, ValueError):
        errors.append("could not determine the transformers version")

    try:
        from verl.utils.fsdp_utils import collect_merged_lora_params  # noqa: F401
    except (ImportError, AttributeError):
        errors.append(
            "the SGLang LoRA sync patch is not installed; rerun src/s2cs/trainer/vendor_setup.sh "
            "with the compatible verl source"
        )
    return errors


def _check_model_artifact(profile: Qwen3LoraProfile) -> list[str]:
    if profile.model_path is None:
        return [
            f"--model-path is required for a real canonical run so the exact {_QWEN_MODEL_REVISION} snapshot is used"
        ]
    root = Path(profile.model_path)
    manifest_path = root / ".s2cs-model-manifest.json"
    if not root.is_dir():
        return [f"staged Qwen model directory is missing: {root}"]
    if not manifest_path.is_file():
        return [f"staged Qwen model manifest is missing: {manifest_path}"]
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        return [f"could not read staged Qwen model manifest: {exc}"]
    errors = []
    if manifest.get("repo_id") != profile.recipe.model:
        errors.append(f"model manifest repository differs: {manifest.get('repo_id')!r}")
    if manifest.get("revision") != _QWEN_MODEL_REVISION:
        errors.append(f"model manifest revision differs: {manifest.get('revision')!r}")
    return errors


def _check_runtime_services(
    root: Path,
    rollout_replicas: int,
    logger: Sequence[str] = (),
) -> list[str]:
    errors: list[str] = []
    required = ("S2CS_MILVUS_URI", "S2CS_PAPERS_DB", "S2CS_EDGES_PATH", "S2CS_MODEL")
    for key in required:
        if not os.environ.get(key):
            errors.append(f"{key} is not set (configure it in {root / '.env'})")
    for key in ("S2CS_PAPERS_DB", "S2CS_EDGES_PATH"):
        value = os.environ.get(key)
        if value:
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = root / path
            if not path.is_file():
                errors.append(f"{key} does not point to a file: {path}")

    if not os.environ.get("S2CS_EMBED_URL"):
        errors.append(
            "set S2CS_EMBED_URL to a BAAI/bge-m3 /encode service; the dense-only "
            "S2CS_EMBED_OPENAI_URL path does not reproduce the legacy hybrid retriever"
        )

    if not os.environ.get("JUDGE_BASE_URL") or not os.environ.get("JUDGE_MODEL"):
        errors.append("JUDGE_BASE_URL and JUDGE_MODEL are required for QA rewards")
    elif os.environ.get("JUDGE_MODEL") != "openai/gpt-oss-120b":
        errors.append("the canonical value4k recipe requires JUDGE_MODEL=openai/gpt-oss-120b")
    if not os.environ.get("JUDGE_API_KEY"):
        errors.append("JUDGE_API_KEY is required for the canonical QA judge")
    judge_url = os.environ.get("JUDGE_BASE_URL", "")
    rollout_ports = range(30_000, 30_000 + rollout_replicas)
    if any(f":{port}" in judge_url for port in rollout_ports):
        errors.append(f"JUDGE_BASE_URL conflicts with the SGLang rollout port range 30000-{29_999 + rollout_replicas}")
    if "wandb" in logger:
        wandb_mode = os.environ.get("WANDB_MODE", "").lower()
        if not os.environ.get("WANDB_API_KEY") and wandb_mode not in {"offline", "disabled"}:
            errors.append(
                "logger includes wandb; set WANDB_API_KEY or explicitly set WANDB_MODE=offline/disabled"
            )
    return errors


def _check_canonical_data(root: Path, parquet_path: Path) -> list[str]:
    errors: list[str] = []
    source = root / _CANONICAL_JSONL
    if not source.is_file():
        errors.append(f"canonical JSONL is missing: {source}")
    elif hashlib.sha256(source.read_bytes()).hexdigest() != _CANONICAL_JSONL_SHA256:
        errors.append(f"canonical JSONL hash mismatch: {source}")

    if parquet_path.resolve() != (root / _CANONICAL_PARQUET).resolve():
        errors.append(f"train/val parquet must be the canonical path: {root / _CANONICAL_PARQUET}")
        return errors
    if not parquet_path.is_file():
        errors.append(f"canonical parquet is missing: {parquet_path}")
        return errors

    try:
        import pyarrow.parquet as pq
    except ImportError:
        errors.append("pyarrow is required to validate the canonical training parquet")
        return errors

    parquet_hash = hashlib.sha256(parquet_path.read_bytes()).hexdigest()
    if parquet_hash != _CANONICAL_PARQUET_SHA256:
        errors.append(f"canonical parquet hash mismatch: {parquet_path}")
    parquet = pq.ParquetFile(parquet_path)
    if parquet.metadata.num_rows != _CANONICAL_ROWS:
        errors.append(f"canonical parquet must contain {_CANONICAL_ROWS} rows, found {parquet.metadata.num_rows}")
    expected_columns = {"data_source", "prompt", "agent_name", "reward_model", "extra_info"}
    actual_columns = set(parquet.schema_arrow.names)
    if actual_columns != expected_columns:
        errors.append(f"canonical parquet columns differ: {sorted(actual_columns)}")
        return errors

    rows = pq.read_table(
        parquet_path,
        columns=["data_source", "agent_name", "reward_model", "extra_info"],
    ).to_pylist()
    if any(row["data_source"] != "s2cs_qa" for row in rows):
        errors.append("canonical parquet contains data_source values other than s2cs_qa")
    if any(row["agent_name"] != "tool_agent" for row in rows):
        errors.append("canonical parquet contains agent_name values other than tool_agent")
    if any(not isinstance(row["reward_model"], dict) or not row["reward_model"].get("ground_truth") for row in rows):
        errors.append("canonical parquet has an invalid reward_model.ground_truth value")

    for index, row in enumerate(rows):
        extra = row["extra_info"]
        if not isinstance(extra, dict):
            errors.append(f"row {index} has a non-struct extra_info value")
            break
        if (
            extra.get("index") != index
            or extra.get("need_tools_kwargs") is not True
            or extra.get("answer_type") != "qa"
            or not extra.get("question")
        ):
            errors.append(f"row {index} has an invalid extra_info contract")
            break
        tools_kwargs = extra.get("tools_kwargs")
        if not isinstance(tools_kwargs, dict) or set(tools_kwargs) != _CANONICAL_TOOLS:
            errors.append(f"row {index} has an invalid extra_info.tools_kwargs schema")
            break
    return errors


def _override_key(override: str) -> str | None:
    if "=" not in override:
        return None
    return override.split("=", 1)[0].lstrip("+")


def _find_override_collisions(
    canonical_overrides: Sequence[str],
    extra_overrides: Sequence[str],
) -> list[str]:
    protected = {key for override in canonical_overrides if (key := _override_key(override)) is not None}
    return sorted(
        {key for override in extra_overrides if (key := _override_key(override)) is not None and key in protected}
    )


def _prepare_environment(
    root: Path,
    run_dir: Path,
    visible_devices: str,
    seal_coefficient: float,
    seal_projection_layers: int,
) -> dict[str, str]:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = visible_devices
    env.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    env.setdefault("PYTORCH_NVML_BASED_CUDA_CHECK", "1")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    env.setdefault("TORCH_NCCL_ASYNC_ERROR_HANDLING", "1")
    env.setdefault("TOKENIZERS_PARALLELISM", "true")
    env.setdefault("HYDRA_FULL_ERROR", "1")
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("RAY_DEDUP_LOGS", "0")
    env.setdefault("OMP_NUM_THREADS", str(min(8, max(1, (os.cpu_count() or 8) // 8))))
    env.setdefault("FLASHINFER_WORKSPACE_BASE", str(run_dir / "flashinfer"))
    env.setdefault("S2CS_REWARD_DUMP", str(run_dir / "reward_traces"))
    env["S2CS_SEAL_COEF"] = str(seal_coefficient)
    env["S2CS_SEAL_PROJ_LAYER"] = str(seal_projection_layers)
    # Keep imports stable when a caller launches outside the repository root.
    src_path = str(root / "src")
    env["PYTHONPATH"] = src_path if not env.get("PYTHONPATH") else f"{src_path}:{env['PYTHONPATH']}"
    return env


def _write_manifest(run_dir: Path, profile: Qwen3LoraProfile, command: Sequence[str]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "flashinfer").mkdir(exist_ok=True)
    manifest = {
        "profile": asdict(profile),
        "derived": {
            "max_model_len": profile.max_model_len,
            "rollout_batch_size": profile.rollout_batch_size,
            "effective_learning_rate": profile.learning_rate,
        },
        "canonical_data": {
            "hf_dataset": _CANONICAL_HF_DATASET,
            "hf_revision": _CANONICAL_HF_REVISION,
            "jsonl_sha256": _CANONICAL_JSONL_SHA256,
            "parquet_sha256": _CANONICAL_PARQUET_SHA256,
            "rows": _CANONICAL_ROWS,
        },
        "model_artifact": {
            "repository": profile.recipe.model,
            "revision": _QWEN_MODEL_REVISION,
            "runtime_path": profile.runtime_model_path,
        },
        "command": list(command),
    }
    (run_dir / "launch_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    (run_dir / "launch_command.sh").write_text(shlex.join(command) + "\n", encoding="utf-8")


def build_parser() -> argparse.ArgumentParser:
    hardware = EightRTX5090Hardware()
    lora = LoraAdaptation()
    parser = argparse.ArgumentParser(
        description="Legacy Qwen3-4B value4k GRPO recipe + LoRA on eight RTX 5090 GPUs",
        epilog=(
            "Extra Hydra overrides may follow `--`; generated recipe keys are protected "
            "unless --allow-noncanonical-overrides is set."
        ),
    )
    parser.add_argument("--train-files", type=Path, help=f"default: {_CANONICAL_PARQUET}")
    parser.add_argument(
        "--val-files",
        type=Path,
        help="must resolve to the same canonical parquet as --train-files",
    )
    parser.add_argument("--experiment-name", default="value4k_band17_qwen3_4b_lora_8x5090")
    parser.add_argument("--project-name", default="trainer_verl_value4k")
    parser.add_argument(
        "--offer-id",
        type=int,
        default=hardware.offer_id,
        help="Vast offer identifier recorded in the launch manifest; does not alter Hydra config",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        help=(
            "optional local snapshot directory pinned to revision "
            f"{_QWEN_MODEL_REVISION}; this changes only artifact location, not recipe semantics"
        ),
    )
    parser.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    parser.add_argument("--lora-rank", type=int, default=lora.rank)
    parser.add_argument("--lora-alpha", type=int, default=lora.alpha)
    parser.add_argument(
        "--lora-learning-rate",
        type=float,
        help="explicit LoRA experiment override; omitted means the legacy 1e-6 learning rate",
    )
    parser.add_argument(
        "--seal-coef",
        type=float,
        default=None,
        help="required unless S2CS_SEAL_COEF is set: 0.02 reproduces lr_seal; 0.0 disables SEAL",
    )
    parser.add_argument("--fsdp-size", type=int, default=hardware.fsdp_size)
    parser.add_argument(
        "--actor-max-token-len-per-gpu",
        type=int,
        default=hardware.actor_max_token_len_per_gpu,
    )
    parser.add_argument(
        "--rollout-log-prob-max-token-len-per-gpu",
        type=int,
        default=hardware.rollout_log_prob_max_token_len_per_gpu,
    )
    parser.add_argument(
        "--ref-log-prob-max-token-len-per-gpu",
        type=int,
        default=hardware.ref_log_prob_max_token_len_per_gpu,
    )
    parser.add_argument(
        "--rollout-gpu-memory-utilization",
        type=float,
        default=hardware.rollout_gpu_memory_utilization,
    )
    parser.add_argument("--rollout-max-num-seqs", type=int, default=hardware.rollout_max_num_seqs)
    parser.add_argument(
        "--rollout-max-num-batched-tokens",
        type=int,
        default=hardware.rollout_max_num_batched_tokens,
    )
    parser.add_argument("--agent-workers", type=int, default=hardware.agent_workers)
    parser.add_argument("--max-actor-checkpoints", type=int, default=hardware.max_actor_checkpoints)
    parser.add_argument("--use-shm", action=argparse.BooleanOptionalAction, default=hardware.use_shm)
    parser.add_argument("--logger", nargs="+", default=["console", "wandb"])
    parser.add_argument("--run-dir", type=Path)
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--skip-hardware-check", action="store_true")
    parser.add_argument("--skip-runtime-service-check", action="store_true")
    parser.add_argument(
        "--allow-noncanonical-overrides",
        action="store_true",
        help="allow an explicit diagnostic run to replace generated recipe values",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    root = _repo_root()
    load_dotenv(root / ".env", override=False)
    parser = build_parser()
    args, extra_overrides = parser.parse_known_args(argv)
    if extra_overrides[:1] == ["--"]:
        extra_overrides = extra_overrides[1:]

    train_files = args.train_files or root / _CANONICAL_PARQUET
    val_files = args.val_files or train_files
    seal_raw = args.seal_coef if args.seal_coef is not None else os.environ.get("S2CS_SEAL_COEF")
    if seal_raw is None:
        parser.error(
            "choose the SEAL policy explicitly with --seal-coef 0.02 (legacy lr_seal) or --seal-coef 0.0 (disabled)"
        )
    try:
        seal_coefficient = float(seal_raw)
    except (TypeError, ValueError):
        parser.error(f"invalid SEAL coefficient: {seal_raw!r}")
    gpu_ids = _visible_gpu_ids(args.gpus)
    if len(gpu_ids) != 8:
        parser.error(f"--gpus must contain exactly eight device IDs, got {args.gpus!r}")

    profile = Qwen3LoraProfile(
        train_files=train_files.expanduser().resolve(),
        val_files=val_files.expanduser().resolve(),
        seal_coefficient=seal_coefficient,
        model_path=str(args.model_path.expanduser().resolve()) if args.model_path else None,
        experiment_name=args.experiment_name,
        project_name=args.project_name,
        logger=tuple(args.logger),
        lora=LoraAdaptation(
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            learning_rate=args.lora_learning_rate,
        ),
        hardware=EightRTX5090Hardware(
            offer_id=args.offer_id,
            fsdp_size=args.fsdp_size,
            actor_max_token_len_per_gpu=args.actor_max_token_len_per_gpu,
            rollout_log_prob_max_token_len_per_gpu=args.rollout_log_prob_max_token_len_per_gpu,
            ref_log_prob_max_token_len_per_gpu=args.ref_log_prob_max_token_len_per_gpu,
            rollout_gpu_memory_utilization=args.rollout_gpu_memory_utilization,
            rollout_max_num_seqs=args.rollout_max_num_seqs,
            rollout_max_num_batched_tokens=args.rollout_max_num_batched_tokens,
            agent_workers=args.agent_workers,
            use_shm=args.use_shm,
            max_actor_checkpoints=args.max_actor_checkpoints,
        ),
    )
    profile.validate()

    run_dir = (args.run_dir or root / "logs" / profile.experiment_name).expanduser().resolve()
    checkpoint_dir = (args.checkpoint_dir or root / "checkpoints" / profile.experiment_name).expanduser().resolve()
    env = _prepare_environment(
        root,
        run_dir,
        args.gpus,
        profile.seal_coefficient,
        profile.recipe.seal_projection_layers,
    )
    # Hardware discovery must observe the selected visibility before importing torch.
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    errors = _check_canonical_data(root, profile.train_files)
    errors.extend(_check_model_artifact(profile))
    if not args.dry_run:
        errors.extend(_check_packages())
        if not args.skip_hardware_check:
            errors.extend(_check_hardware(profile.hardware.num_gpus, profile.hardware.use_shm))
    if not args.skip_runtime_service_check and not args.dry_run:
        errors.extend(
            _check_runtime_services(
                root,
                profile.hardware.num_gpus,
                profile.logger,
            )
        )
    if errors:
        raise RuntimeError("preflight failed:\n" + "\n".join(f"- {error}" for error in errors))

    overrides = profile.hydra_overrides(root, checkpoint_dir)
    collisions = _find_override_collisions(overrides, extra_overrides)
    if collisions and not args.allow_noncanonical_overrides:
        parser.error(
            "extra Hydra overrides would replace protected profile keys: "
            + ", ".join(collisions)
            + "; use the corresponding hardware/LoRA option, or add "
            "--allow-noncanonical-overrides for a clearly non-canonical diagnostic run"
        )
    config_dir = (
        root / "src" / "s2cs" / "trainer" / "vendor" / "verl_patched" / "examples" / "sglang_multiturn" / "config"
    )
    command = [
        sys.executable,
        "-m",
        "verl.trainer.main_ppo",
        f"--config-path={config_dir}",
        "--config-name=google_search_browse_multiturn_grpo",
        *overrides,
        *extra_overrides,
    ]

    print(
        json.dumps(
            {
                "model": profile.recipe.model,
                "model_revision": _QWEN_MODEL_REVISION,
                "runtime_model_path": profile.runtime_model_path,
                "offer_id": profile.hardware.offer_id,
                "gpus": args.gpus,
                "rollout_tp": 1,
                "rollout_replicas": profile.hardware.num_gpus,
                "fsdp_size": profile.hardware.fsdp_size,
                "prompts_per_step": profile.recipe.train_batch_size,
                "trajectories_per_step": profile.rollout_batch_size,
                "max_model_len": profile.max_model_len,
                "seal_coefficient": profile.seal_coefficient,
                "learning_rate": profile.learning_rate,
                "run_dir": str(run_dir),
                "checkpoint_dir": str(checkpoint_dir),
            },
            indent=2,
        )
    )
    print(shlex.join(command))
    if args.dry_run:
        return 0

    _write_manifest(run_dir, profile, command)
    subprocess.run(command, cwd=root, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
