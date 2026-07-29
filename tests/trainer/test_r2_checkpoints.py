import io
import json
from pathlib import Path

from scripts.r2_checkpoints import (
    download_latest_checkpoint,
    read_completed_checkpoint,
    upload_completed_checkpoint,
)

_IMAGE = "ghcr.io/example/s2cs-vast@sha256:" + "a" * 64
_CONFIG = "b" * 64


class _NotFound(RuntimeError):
    response = {"Error": {"Code": "404"}}


class _FakeClient:
    class exceptions:
        ClientError = _NotFound

    def __init__(self):
        self.objects = {}
        self.events = []

    def head_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _NotFound
        return {"ContentLength": len(self.objects[Key]["body"]), "Metadata": self.objects[Key]["metadata"]}

    def get_object(self, Bucket, Key):
        if Key not in self.objects:
            raise _NotFound
        return {"Body": io.BytesIO(self.objects[Key]["body"])}

    def upload_file(self, Filename, Bucket, Key, ExtraArgs):
        self.events.append(("file", Key))
        self.objects[Key] = {
            "body": Path(Filename).read_bytes(),
            "metadata": ExtraArgs["Metadata"],
        }

    def put_object(self, Bucket, Key, Body, ContentLength, Metadata, **_kwargs):
        assert ContentLength == len(Body)
        self.events.append(("marker", Key))
        self.objects[Key] = {"body": Body, "metadata": Metadata}

    def list_objects_v2(self, Bucket, Prefix, **_kwargs):
        return {
            "IsTruncated": False,
            "Contents": [{"Key": key} for key in sorted(self.objects) if key.startswith(Prefix)],
        }

    def download_file(self, Bucket, Key, Filename):
        Path(Filename).write_bytes(self.objects[Key]["body"])


def _checkpoint(tmp_path: Path, step: int = 20) -> Path:
    root = tmp_path / "checkpoints"
    complete = root / f"global_step_{step}"
    (complete / "actor").mkdir(parents=True)
    (complete / "actor/model.safetensors").write_bytes(b"model")
    (complete / "optimizer.pt").write_bytes(b"optimizer")
    (root / "latest_checkpointed_iteration.txt").write_text(f"{step}\n", encoding="utf-8")
    return root


def test_upload_writes_complete_json_last_and_verifies_sizes(tmp_path: Path):
    client = _FakeClient()
    root = _checkpoint(tmp_path)

    result = upload_completed_checkpoint(
        client=client,
        bucket="private",
        prefix="s2cs/checkpoints",
        experiment="noseal-run",
        source_root=root,
        image_digest=_IMAGE,
        config_fingerprint=_CONFIG,
    )

    assert result["status"] == "uploaded"
    assert client.events[-1][0] == "marker"
    marker_key = "s2cs/checkpoints/noseal-run/global_step_20/complete.json"
    marker = json.loads(client.objects[marker_key]["body"])
    assert marker["step"] == 20
    assert marker["image_digest"] == _IMAGE
    assert marker["config_fingerprint"] == _CONFIG
    assert marker["files"] == [
        {"bytes": 5, "path": "actor/model.safetensors"},
        {"bytes": 9, "path": "optimizer.pt"},
    ]
    assert all("sha256" not in item for item in marker["files"])
    assert marker["verification_policy"] == (
        "file-list+size+complete-marker; no-full-checkpoint-sha256"
    )


def test_partial_checkpoint_is_ignored_without_completion_marker(tmp_path: Path):
    root = tmp_path / "checkpoints"
    partial = root / "global_step_20.partial"
    partial.mkdir(parents=True)
    (partial / "optimizer.pt").write_bytes(b"partial")

    assert read_completed_checkpoint(root) is None


def test_downloader_selects_only_latest_checkpoint_with_complete_marker(tmp_path: Path):
    client = _FakeClient()
    source = _checkpoint(tmp_path / "source", step=20)
    upload_completed_checkpoint(
        client=client,
        bucket="private",
        prefix="s2cs/checkpoints",
        experiment="noseal-run",
        source_root=source,
        image_digest=_IMAGE,
        config_fingerprint=_CONFIG,
    )
    # A newer incomplete upload must not be selected.
    client.objects["s2cs/checkpoints/noseal-run/global_step_40/optimizer.pt"] = {
        "body": b"incomplete",
        "metadata": {},
    }

    destination = tmp_path / "restored"
    result = download_latest_checkpoint(
        client=client,
        bucket="private",
        prefix="s2cs/checkpoints",
        experiment="noseal-run",
        destination_root=destination,
    )

    assert result["status"] == "downloaded"
    assert result["step"] == 20
    assert (destination / "global_step_20/actor/model.safetensors").read_bytes() == b"model"
    assert (destination / "latest_checkpointed_iteration.txt").read_text(encoding="utf-8") == "20\n"
