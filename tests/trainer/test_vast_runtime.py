import json
from pathlib import Path


def test_milvus_uses_packaged_config_with_external_etcd_and_minio():
    repo_root = Path(__file__).resolve().parents[2]
    script = (repo_root / "deploy/vast/bin/start-milvus.sh").read_text(encoding="utf-8")

    assert 'ETCD_USE_EMBED="${ETCD_USE_EMBED:-false}"' in script
    assert 'COMMON_STORAGETYPE="${COMMON_STORAGETYPE:-remote}"' in script
    assert 'MINIO_ADDRESS="${MINIO_ADDRESS:-127.0.0.1}"' in script
    assert 'MINIO_PORT="${MINIO_PORT:-9000}"' in script
    assert "cd /opt/milvus-root/etc/milvus" in script
    assert script.index("cd /opt/milvus-root/etc/milvus") < script.index(
        "exec /opt/milvus-root/usr/bin/milvus run standalone"
    )


def test_instance_request_provisions_large_shared_memory():
    repo_root = Path(__file__).resolve().parents[2]
    request = json.loads(
        (repo_root / "deploy/vast/instance-request.json.example").read_text(
            encoding="utf-8"
        )
    )

    assert request["disk"] == 500
    assert request["runtype"] == "ssh_direct"
    assert "--shm-size=64g" in request["env"]


def test_runtime_image_checks_trainer_modules_and_lora_sync_patch():
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "deploy/vast/Dockerfile").read_text(encoding="utf-8")

    for module in ("verl", "sglang", "peft", "transformers", "flash_attn", "flashinfer"):
        assert module in dockerfile
    assert "collect_merged_lora_params" in dockerfile


def test_image_workflow_verifies_anonymous_digest():
    repo_root = Path(__file__).resolve().parents[2]
    workflow = (repo_root / ".github/workflows/build-vast-runtime.yml").read_text(
        encoding="utf-8"
    )

    assert "ghcr.io/token?scope=repository:" in workflow
    assert "docker-content-digest:" in workflow
    assert "steps.build.outputs.digest" in workflow
    assert "api.github.com/user/packages" not in workflow
