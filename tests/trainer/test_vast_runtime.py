import hashlib
import importlib.util
import json
import socket
import sys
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
    script = (repo_root / "deploy/vast/bin/start-milvus.sh").read_text(encoding="utf-8")
    user_config = (repo_root / "deploy/vast/milvus-user.yaml").read_text(encoding="utf-8")
    dockerfile = (repo_root / "deploy/vast/Dockerfile").read_text(encoding="utf-8")
    supervisor = (repo_root / "deploy/vast/supervisord.conf").read_text(encoding="utf-8")

    for role in ("proxy", "rootCoord", "queryNode", "dataNode", "streamingNode"):
        assert f"{role}:\n  ip: 127.0.0.1\n" in user_config
    assert "COPY deploy/vast/milvus-user.yaml" in dockerfile
    assert "milvus-v2.6.15-loopback.patch" in dockerfile
    assert "COPY --from=milvus-builder" in dockerfile
    assert "build-milvus-loopback build" in dockerfile
    assert "make milvus" not in dockerfile
    assert "milvus_metrics_loopback_guard.py" in script
    assert "--ready-file" in script
    assert 'wait -n -p exited_pid "${milvus_pid}" "${guard_pid}"' in script
    assert "child_is_running()" in script
    assert "guard_ready_matches_process()" in script
    startup_start = script.index("for _ in {1..720}")
    startup_poll = script[startup_start : script.index("wait -n", startup_start)]
    assert 'child_is_running "${milvus_pid}"' in startup_poll
    assert 'child_is_running "${guard_pid}"' in startup_poll
    assert "guard_ready_matches_process" in startup_poll
    assert 'cleanup_mode="fail-closed"' in script
    assert 'kill -KILL "${child_pid}"' in script
    milvus_supervisor = supervisor[supervisor.index("[program:milvus]") : supervisor.index("[program:embed]")]
    assert "autorestart=unexpected" in milvus_supervisor
    assert "exitcodes=0,70" in milvus_supervisor
    assert "startretries=0" in milvus_supervisor
    startup_failure = 'echo "Milvus loopback listener validation failed during startup"'
    guard_failure = 'echo "Milvus loopback management-port guard exited unexpectedly"'
    for failure in (startup_failure, guard_failure):
        failure_offset = script.index(failure)
        fail_closed_offset = script.index(
            'cleanup_mode="fail-closed"',
            failure_offset,
        )
        assert fail_closed_offset < script.index("exit 70", fail_closed_offset)


def test_milvus_source_patch_is_pinned_and_covers_plain_tls_and_management():
    repo_root = Path(__file__).resolve().parents[2]
    patch = (repo_root / "deploy/vast/patches/milvus-v2.6.15-loopback.patch").read_text(encoding="utf-8")
    patch_sha256 = hashlib.sha256(patch.encode("utf-8")).hexdigest()
    versions = (repo_root / "deploy/vast/versions.env").read_text(encoding="utf-8")

    assert patch.count("address := net.JoinHostPort(config.ip") == 4
    assert '+\tDefaultListenHost = "127.0.0.1"' in patch
    assert patch.count("return net.JoinHostPort(DefaultListenHost,") == 2
    assert ("MILVUS_SOURCE_COMMIT=148c06a44f018e8407ab22e6655173c602cafd41") in versions
    assert f"MILVUS_LOOPBACK_PATCH_SHA256={patch_sha256}" in versions
    assert "MILVUS_SOURCE_TARBALL_SHA256=" in versions
    assert "MILVUS_BUILDER_IMAGE=" in versions
    assert "MILVUS_LOOPBACK_PATCH_SHA256=" in versions


def test_milvus_loopback_guard_parses_and_rejects_unsafe_listeners():
    repo_root = Path(__file__).resolve().parents[2]
    guard_path = repo_root / "deploy/vast/bin/milvus_metrics_loopback_guard.py"
    spec = importlib.util.spec_from_file_location("milvus_loopback_guard", guard_path)
    assert spec is not None and spec.loader is not None
    guard = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = guard
    try:
        spec.loader.exec_module(guard)
    finally:
        sys.modules.pop(spec.name, None)

    table = """\
  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode
   0: 0100007F:4C4A 00000000:0000 0A 00000000:00000000 00:00000000 00000000 0 0 123 1
"""
    parsed = guard._parse_tcp_table(table, socket.AF_INET)
    assert parsed[123] == guard.Listener(host="127.0.0.1", port=19530, inode=123)

    safe = frozenset(guard.Listener(host=guard.LOOPBACK_HOST, port=port, inode=port) for port in guard.EXPECTED_PORTS)
    assert guard._validate_listeners(safe, require_complete=True) == (True, None)

    wildcard = frozenset({guard.Listener(host="::", port=19530, inode=999)})
    complete, violation = guard._validate_listeners(
        wildcard,
        require_complete=False,
    )
    assert not complete
    assert violation is not None and "non-loopback" in violation


def test_instance_request_provisions_large_shared_memory():
    repo_root = Path(__file__).resolve().parents[2]
    request = json.loads((repo_root / "deploy/vast/instance-request.json.example").read_text(encoding="utf-8"))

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


def test_runtime_image_composes_canonical_hydra_config_during_build():
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "deploy/vast/Dockerfile").read_text(encoding="utf-8")
    patch = (repo_root / "src/s2cs/trainer/patches/0015-hydra-package-config-searchpath.patch").read_text(
        encoding="utf-8"
    )

    assert "-    - file://verl/trainer/config" in patch
    assert "+    - pkg://verl.trainer.config" in patch
    assert "python -m verl.trainer.main_ppo" in dockerfile
    assert "--config-name=google_search_browse_multiturn_grpo" in dockerfile
    assert "--cfg job >/dev/null" in dockerfile


def test_milvus_private_libraries_are_not_exported_image_wide():
    repo_root = Path(__file__).resolve().parents[2]
    dockerfile = (repo_root / "deploy/vast/Dockerfile").read_text(encoding="utf-8")
    script = (repo_root / "deploy/vast/bin/start-milvus.sh").read_text(encoding="utf-8")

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
    worker_patch = (repo_root / "src/s2cs/trainer/patches/0004-worker-env-nvml-s2cs.patch").read_text(encoding="utf-8")

    assert "--host 127.0.0.1" in start
    assert "--secret-file" in start
    assert "[program:judge-proxy]" in supervisor
    assert "JUDGE_API_KEY" in worker_patch
    assert "OPENROUTER_API_KEY" not in worker_patch
    assert "JUDGE_PROXY_SECRET_FILE" not in worker_patch
    assert "S2CS_EMBED_OPENAI_KEY" not in worker_patch


def test_training_wrapper_does_not_require_git_metadata_in_the_image():
    repo_root = Path(__file__).resolve().parents[2]
    wrapper = (repo_root / "scripts/train_qwen3_4b_lora_8x5090.sh").read_text(encoding="utf-8")

    assert "BASH_SOURCE" in wrapper
    assert "git rev-parse" not in wrapper


def test_lab_metadata_uploader_does_not_require_jq():
    repo_root = Path(__file__).resolve().parents[2]
    uploader = (repo_root / "scripts/upload_vast_metadata.sh").read_text(encoding="utf-8")

    assert "python3 -" in uploader
    assert "jq " not in uploader


def test_image_workflow_verifies_anonymous_digest():
    repo_root = Path(__file__).resolve().parents[2]
    workflow = (repo_root / ".github/workflows/build-vast-runtime.yml").read_text(encoding="utf-8")

    assert "ghcr.io/token?scope=repository:" in workflow
    assert "docker-content-digest:" in workflow
    assert "steps.build.outputs.digest" in workflow
    assert "api.github.com/user/packages" not in workflow
    assert "<<'CONTAINER'" in workflow
    assert workflow.count("python - <<'PY'") >= 2
    assert 'python -c "\n' not in workflow
