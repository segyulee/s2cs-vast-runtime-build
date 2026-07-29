import importlib.util
import json
import threading
import urllib.error
import urllib.request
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
        "/opt/milvus-root/usr/bin/milvus run standalone &"
    )


def test_milvus_client_and_management_ports_are_forced_to_loopback():
    repo_root = Path(__file__).resolve().parents[2]
    script = (repo_root / "deploy/vast/bin/start-milvus.sh").read_text(
        encoding="utf-8"
    )
    user_config = (repo_root / "deploy/vast/milvus-user.yaml").read_text(
        encoding="utf-8"
    )
    dockerfile = (repo_root / "deploy/vast/Dockerfile").read_text(encoding="utf-8")

    assert "proxy:\n  ip: 127.0.0.1\n" in user_config
    assert "COPY deploy/vast/milvus-user.yaml" in dockerfile
    assert "milvus_metrics_loopback_guard.py" in script
    assert "http://127.0.0.1:9091/_s2cs_loopback_guard" in script
    assert 'wait -n -p exited_pid "${milvus_pid}" "${guard_pid}"' in script


def test_milvus_management_guard_has_a_fixed_loopback_bind_and_no_file_server():
    repo_root = Path(__file__).resolve().parents[2]
    guard_path = (
        repo_root / "deploy/vast/bin/milvus_metrics_loopback_guard.py"
    )
    spec = importlib.util.spec_from_file_location("milvus_loopback_guard", guard_path)
    assert spec is not None and spec.loader is not None
    guard = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(guard)

    assert guard.LOOPBACK_HOST == "127.0.0.1"
    assert guard.MANAGEMENT_PORT == 9091
    server = guard.LoopbackGuardServer(
        (guard.LOOPBACK_HOST, 0), guard.LoopbackGuardHandler
    )
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address
        assert host == "127.0.0.1"
        with urllib.request.urlopen(
            f"http://127.0.0.1:{port}{guard.READY_PATH}", timeout=2
        ) as response:
            assert response.status == 204
            assert response.read() == b""
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/etc/passwd", timeout=2)
        except urllib.error.HTTPError as exc:
            assert exc.code == 404
        else:
            raise AssertionError("guard unexpectedly served an arbitrary path")
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=2)


def test_instance_request_provisions_large_shared_memory():
    repo_root = Path(__file__).resolve().parents[2]
    request = json.loads(
        (repo_root / "deploy/vast/instance-request.json.example").read_text(
            encoding="utf-8"
        )
    )

    assert request["disk"] == 700
    assert request["runtype"] == "ssh_direct"
    assert "--shm-size=64g" in request["env"]


def test_runtime_image_checks_trainer_modules_and_lora_sync_patch():
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "deploy/vast/Dockerfile").read_text(encoding="utf-8")

    for module in ("verl", "sglang", "peft", "transformers", "flash_attn", "flashinfer"):
        assert module in dockerfile
    assert "boto3" in dockerfile
    assert "collect_merged_lora_params" in dockerfile
    assert "test_judge_credential_proxy.py" in dockerfile
    assert "test_r2_checkpoints.py" in dockerfile
    assert "test_seal_loss.py" in dockerfile
    assert "test_s2cs_tool.py" in dockerfile


def test_milvus_private_libraries_are_not_exported_image_wide():
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "deploy/vast/Dockerfile").read_text(encoding="utf-8")
    script = (repo_root / "deploy/vast/bin/start-milvus.sh").read_text(
        encoding="utf-8"
    )

    assert "LD_LIBRARY_PATH=/opt/milvus-root/usr/lib/milvus" not in dockerfile
    assert 'milvus_library_path="/opt/milvus-root/usr/lib/milvus"' in script
    assert 'export LD_LIBRARY_PATH="${milvus_library_path}' in script


def test_runtime_scripts_address_the_workspace_supervisor_socket():
    repo_root = Path(__file__).resolve().parents[2]
    for relative_path in (
        "deploy/vast/onstart.sh",
        "deploy/vast/entrypoint.sh",
        "scripts/restore_milvus_cold_snapshot.sh",
    ):
        script = (repo_root / relative_path).read_text(encoding="utf-8")
        assert "unix:///workspace/services/supervisor.sock" in script
        assert "supervisorctl -c /etc/supervisor/supervisord.conf" not in script


def test_judge_proxy_is_loopback_file_backed_and_supervised():
    repo_root = Path(__file__).resolve().parents[2]
    start = (repo_root / "deploy/vast/bin/start-judge-proxy.sh").read_text(encoding="utf-8")
    supervisor = (repo_root / "deploy/vast/supervisord.conf").read_text(encoding="utf-8")
    worker_patch = (
        repo_root / "src/s2cs/trainer/patches/0004-worker-env-nvml-s2cs.patch"
    ).read_text(encoding="utf-8")

    assert "--host 127.0.0.1" in start
    assert "--secret-file" in start
    assert "[program:judge-proxy]" in supervisor
    assert "JUDGE_API_KEY" in worker_patch
    assert "OPENROUTER_API_KEY" not in worker_patch
    assert "JUDGE_PROXY_SECRET_FILE" not in worker_patch
    assert "S2CS_EMBED_OPENAI_KEY" not in worker_patch


def test_training_wrapper_does_not_require_git_metadata_in_the_image():
    repo_root = Path(__file__).resolve().parents[2]
    wrapper = (repo_root / "scripts/train_qwen3_4b_lora_8x5090.sh").read_text(
        encoding="utf-8"
    )

    assert "BASH_SOURCE" in wrapper
    assert "git rev-parse" not in wrapper


def test_lab_metadata_uploader_does_not_require_jq():
    repo_root = Path(__file__).resolve().parents[2]
    uploader = (repo_root / "scripts/upload_vast_metadata.sh").read_text(
        encoding="utf-8"
    )

    assert "python3 -" in uploader
    assert "jq " not in uploader


def test_image_workflow_verifies_anonymous_digest():
    repo_root = Path(__file__).resolve().parents[2]
    workflow = (repo_root / ".github/workflows/build-vast-runtime.yml").read_text(
        encoding="utf-8"
    )

    assert "ghcr.io/token?scope=repository:" in workflow
    assert "docker-content-digest:" in workflow
    assert "steps.build.outputs.digest" in workflow
    assert "api.github.com/user/packages" not in workflow
