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
