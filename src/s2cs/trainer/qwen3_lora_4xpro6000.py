"""Launch the canonical no-SEAL value4k LoRA recipe on four RTX PRO 6000 GPUs.

This module deliberately reuses the audited legacy recipe and LoRA adaptation
from :mod:`s2cs.trainer.qwen3_lora_8x5090`. Only the hardware topology changes:
four 96 GiB rollout replicas replace eight 32 GiB replicas, while rollout
``n=8``, batch sizes, context, optimizer, PPO, and lifecycle semantics stay
fixed.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass, fields
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Sequence
from urllib.parse import urlsplit

from dotenv import load_dotenv

from s2cs.trainer import qwen3_lora_8x5090 as audited

_DEFAULT_OFFER_ID = 28_705_524
_EXPECTED_GPUS = 4
_MIN_GPU_MEMORY_GIB = 90.0
_JUDGE_PROXY_API_KEY = "s2cs-local-proxy"
_JUDGE_PROXY_PORT = 8010
_FORBIDDEN_PRODUCTION_ENV = (
    "OPENROUTER_API_KEY",
    "S2CS_EMBED_OPENAI_URL",
    "S2CS_EMBED_OPENAI_MODEL",
    "S2CS_EMBED_OPENAI_KEY",
)
_PACKAGE_CONTRACT = {
    "boto3": "1.40.61",
    "hydra-core": "1.3.2",
    "peft": "0.17.1",
    "sglang": "0.5.7",
    "torch-memory-saver": "0.0.9",
    "torchao": "0.15.0",
    "torchdata": "0.11.0",
    "wandb": "0.23.1",
}


@dataclass(frozen=True)
class FourRTXPRO6000Hardware(audited.EightRTX5090Hardware):
    """Hardware-only overlay for the four-GPU RTX PRO 6000 run."""

    offer_id: int = _DEFAULT_OFFER_ID
    num_gpus: int = _EXPECTED_GPUS


def _as_audited_eight_gpu_hardware(hardware: FourRTXPRO6000Hardware) -> audited.EightRTX5090Hardware:
    """Build an eight-GPU validation surrogate without changing recipe fields."""
    values = {item.name: getattr(hardware, item.name) for item in fields(audited.EightRTX5090Hardware)}
    values["num_gpus"] = 8
    return audited.EightRTX5090Hardware(**values)


def validate_profile(profile: audited.Qwen3LoraProfile) -> None:
    """Validate canonical semantics plus the explicit four-GPU topology."""
    errors: list[str] = []
    if profile.hardware.num_gpus != _EXPECTED_GPUS:
        errors.append(f"this profile requires exactly {_EXPECTED_GPUS} GPUs")
    if profile.hardware.fsdp_size != 2:
        errors.append("the fixed four-GPU topology requires fsdp_size=2")
    if profile.seal_coefficient != 0.0:
        errors.append("the four-GPU production profile is no-SEAL and requires --seal-coef 0.0")
    if "noseal" not in profile.experiment_name.lower():
        errors.append("the experiment name must contain 'noseal'")
    if profile.recipe != audited.LegacyValue4kRecipe():
        errors.append("canonical LegacyValue4kRecipe values may not be changed")
    if profile.lora != audited.LoraAdaptation():
        errors.append("canonical LoRA rank/alpha/target/LR must remain 32/32/all-linear/1e-6")
    if errors:
        raise ValueError("\n".join(f"- {error}" for error in errors))

    audited_profile = audited.Qwen3LoraProfile(
        train_files=profile.train_files,
        val_files=profile.val_files,
        seal_coefficient=profile.seal_coefficient,
        model_path=profile.model_path,
        experiment_name=profile.experiment_name,
        project_name=profile.project_name,
        logger=profile.logger,
        recipe=profile.recipe,
        lora=profile.lora,
        hardware=_as_audited_eight_gpu_hardware(profile.hardware),
    )
    audited_profile.validate()


def _check_hardware(use_shm: bool) -> list[str]:
    errors: list[str] = []
    try:
        import torch
    except ImportError:
        return ["PyTorch is not installed; use the immutable Vast training image"]

    if not torch.cuda.is_available():
        errors.append("CUDA is not available to PyTorch")
    elif torch.cuda.device_count() != _EXPECTED_GPUS:
        errors.append(f"expected {_EXPECTED_GPUS} visible GPUs, found {torch.cuda.device_count()}")
    else:
        for index in range(_EXPECTED_GPUS):
            props = torch.cuda.get_device_properties(index)
            memory_gib = props.total_memory / 2**30
            if memory_gib < _MIN_GPU_MEMORY_GIB:
                errors.append(
                    f"cuda:{index} ({props.name}) has {memory_gib:.1f} GiB; "
                    f"at least {_MIN_GPU_MEMORY_GIB:.0f} GiB is required"
                )
            normalized_name = props.name.upper().replace("_", " ")
            if "PRO 6000" not in normalized_name:
                errors.append(f"cuda:{index} is {props.name}, not an RTX PRO 6000")

    if use_shm:
        shm = Path("/dev/shm")
        if not shm.is_dir():
            errors.append("/dev/shm is unavailable; pass --no-use-shm")
        else:
            free_gib = shutil.disk_usage(shm).free / 2**30
            if free_gib < 32:
                errors.append(f"/dev/shm has only {free_gib:.1f} GiB free; provide at least 32 GiB")
    return errors


def prepare_environment(
    root: Path,
    run_dir: Path,
    visible_devices: str,
    seal_coefficient: float,
    seal_projection_layers: int,
) -> dict[str, str]:
    """Build a torch-memory-saver-compatible worker environment."""
    env = audited._prepare_environment(
        root,
        run_dir,
        visible_devices,
        seal_coefficient,
        seal_projection_layers,
    )
    # torch-memory-saver 0.0.9 rejects the expandable-segments allocator.
    # The vendored verl patch honors this guard for its runtime toggles.
    env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
    env.pop("PYTORCH_ALLOC_CONF", None)
    for key in (*_FORBIDDEN_PRODUCTION_ENV, "JUDGE_PROXY_SECRET_FILE"):
        env.pop(key, None)
    # The actual upstream key belongs only to the loopback proxy process.
    env["JUDGE_API_KEY"] = _JUDGE_PROXY_API_KEY
    env["S2CS_DISABLE_EXPANDABLE_SEGMENTS"] = "1"
    return env


def check_production_environment(environ: dict[str, str] | os._Environ[str] | None = None) -> list[str]:
    """Enforce local hybrid retrieval and a dummy-key loopback judge path."""
    values = os.environ if environ is None else environ
    errors = [
        f"{key} is forbidden in the production 4xPRO6000 environment"
        for key in _FORBIDDEN_PRODUCTION_ENV
        if values.get(key)
    ]
    base_url = values.get("JUDGE_BASE_URL", "")
    parsed = urlsplit(base_url)
    if (
        parsed.scheme != "http"
        or parsed.hostname != "127.0.0.1"
        or parsed.port != _JUDGE_PROXY_PORT
        or parsed.path.rstrip("/") != "/v1"
        or parsed.username
        or parsed.password
        or parsed.query
        or parsed.fragment
    ):
        errors.append(
            f"JUDGE_BASE_URL must be the loopback credential proxy at "
            f"http://127.0.0.1:{_JUDGE_PROXY_PORT}/v1"
        )
    if values.get("JUDGE_API_KEY") != _JUDGE_PROXY_API_KEY:
        errors.append(f"JUDGE_API_KEY must be the non-secret proxy dummy value {_JUDGE_PROXY_API_KEY!r}")
    return errors


def check_package_contract() -> list[str]:
    errors = []
    for package, expected in _PACKAGE_CONTRACT.items():
        try:
            actual = version(package)
        except PackageNotFoundError:
            errors.append(f"required package is missing: {package}=={expected}")
            continue
        if actual != expected:
            errors.append(f"{package} version is {actual}; expected {expected}")
    return errors


def build_parser() -> argparse.ArgumentParser:
    hardware = FourRTXPRO6000Hardware()
    lora = audited.LoraAdaptation()
    parser = argparse.ArgumentParser(
        description="Canonical no-SEAL Qwen3-4B value4k LoRA on four RTX PRO 6000 GPUs",
        epilog=(
            "Extra Hydra overrides may follow `--`; generated recipe keys are protected "
            "unless --allow-noncanonical-overrides is set."
        ),
    )
    parser.add_argument("--train-files", type=Path, help=f"default: {audited._CANONICAL_PARQUET}")
    parser.add_argument("--val-files", type=Path, help="must be the same canonical parquet as --train-files")
    parser.add_argument(
        "--experiment-name",
        default="value4k-band17-lora-noseal-4xpro6000-v1",
    )
    parser.add_argument("--project-name", default="trainer_verl_value4k")
    parser.add_argument(
        "--offer-id",
        type=int,
        default=hardware.offer_id,
        help="Vast offer identifier recorded in the manifest; does not alter Hydra config",
    )
    parser.add_argument("--model-path", type=Path)
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--lora-rank", type=int, default=lora.rank)
    parser.add_argument("--lora-alpha", type=int, default=lora.alpha)
    parser.add_argument("--lora-learning-rate", type=float)
    parser.add_argument(
        "--seal-coef",
        type=float,
        default=None,
        help="required and must be 0.0 for the fixed no-SEAL policy",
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
    parser.add_argument("--allow-noncanonical-overrides", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    root = audited._repo_root()
    load_dotenv(root / ".env", override=False)
    parser = build_parser()
    args, extra_overrides = parser.parse_known_args(argv)
    if extra_overrides[:1] == ["--"]:
        extra_overrides = extra_overrides[1:]

    train_files = args.train_files or root / audited._CANONICAL_PARQUET
    val_files = args.val_files or train_files
    seal_raw = args.seal_coef if args.seal_coef is not None else os.environ.get("S2CS_SEAL_COEF")
    if seal_raw is None:
        parser.error("the fixed policy requires an explicit --seal-coef 0.0")
    try:
        seal_coefficient = float(seal_raw)
    except (TypeError, ValueError):
        parser.error(f"invalid SEAL coefficient: {seal_raw!r}")

    gpu_ids = audited._visible_gpu_ids(args.gpus)
    if len(gpu_ids) != _EXPECTED_GPUS:
        parser.error(f"--gpus must contain exactly {_EXPECTED_GPUS} device IDs, got {args.gpus!r}")

    hardware = FourRTXPRO6000Hardware(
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
    )
    profile = audited.Qwen3LoraProfile(
        train_files=train_files.expanduser().resolve(),
        val_files=val_files.expanduser().resolve(),
        seal_coefficient=seal_coefficient,
        model_path=str(args.model_path.expanduser().resolve()) if args.model_path else None,
        experiment_name=args.experiment_name,
        project_name=args.project_name,
        logger=tuple(args.logger),
        lora=audited.LoraAdaptation(
            rank=args.lora_rank,
            alpha=args.lora_alpha,
            learning_rate=args.lora_learning_rate,
        ),
        hardware=hardware,
    )
    validate_profile(profile)

    run_dir = (args.run_dir or root / "logs" / profile.experiment_name).expanduser().resolve()
    checkpoint_dir = (args.checkpoint_dir or root / "checkpoints" / profile.experiment_name).expanduser().resolve()
    env = prepare_environment(
        root,
        run_dir,
        args.gpus,
        profile.seal_coefficient,
        profile.recipe.seal_projection_layers,
    )
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpus

    errors = audited._check_canonical_data(root, profile.train_files)
    errors.extend(audited._check_model_artifact(profile))
    if not args.dry_run:
        errors.extend(check_production_environment())
        errors.extend(audited._check_packages())
        errors.extend(check_package_contract())
        if not args.skip_hardware_check:
            errors.extend(_check_hardware(profile.hardware.use_shm))
    if not args.skip_runtime_service_check and not args.dry_run:
        errors.extend(
            audited._check_runtime_services(
                root,
                profile.hardware.num_gpus,
                profile.logger,
            )
        )
    if errors:
        raise RuntimeError("preflight failed:\n" + "\n".join(f"- {error}" for error in errors))

    overrides = profile.hydra_overrides(root, checkpoint_dir)
    collisions = audited._find_override_collisions(overrides, extra_overrides)
    if collisions and not args.allow_noncanonical_overrides:
        parser.error(
            "extra Hydra overrides would replace protected profile keys: "
            + ", ".join(collisions)
            + "; use a hardware/LoRA option or mark a diagnostic run explicitly"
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
                "model_revision": audited._QWEN_MODEL_REVISION,
                "runtime_model_path": profile.runtime_model_path,
                "offer_id": profile.hardware.offer_id,
                "gpus": args.gpus,
                "rollout_tp": 1,
                "rollout_replicas": profile.hardware.num_gpus,
                "fsdp_size": profile.hardware.fsdp_size,
                "train_batch_size": profile.recipe.train_batch_size,
                "val_batch_size": profile.recipe.val_batch_size,
                "rollout_n": profile.recipe.rollout_n,
                "prompts_per_step": profile.recipe.train_batch_size,
                "trajectories_per_step": profile.rollout_batch_size,
                "max_model_len": profile.max_model_len,
                "max_prompt_length": profile.recipe.max_prompt_length,
                "max_response_length": profile.recipe.max_response_length,
                "max_assistant_turns": profile.recipe.max_assistant_turns,
                "max_turn_length": profile.recipe.max_turn_length,
                "seal_coefficient": profile.seal_coefficient,
                "learning_rate": profile.learning_rate,
                "temperature": profile.recipe.temperature,
                "top_p": profile.recipe.top_p,
                "top_k": profile.recipe.top_k,
                "total_epochs": profile.recipe.total_epochs,
                "save_frequency": profile.recipe.save_freq,
                "lora_rank": profile.lora.rank,
                "lora_alpha": profile.lora.alpha,
                "lora_target_modules": profile.lora.target_modules,
                "topology_change": "8 rollout replicas -> 4; canonical rollout n remains 8",
                "run_dir": str(run_dir),
                "checkpoint_dir": str(checkpoint_dir),
            },
            indent=2,
        )
    )
    print(shlex.join(command))
    if args.dry_run:
        return 0

    audited._write_manifest(run_dir, profile, command)
    subprocess.run(command, cwd=root, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
