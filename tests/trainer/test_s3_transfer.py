import hashlib
import json
import stat
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts.s3_transfer import (
    FileSlice,
    _client,
    build_parser,
    load_credentials,
    presign_plan,
    upload_part,
    verify_plan,
)


class _FakeClient:
    class exceptions:
        ClientError = RuntimeError

    def head_object(self, Bucket, Key):
        assert Bucket == "private-bucket"
        return {
            "ContentLength": 4,
            "Metadata": {"sha256": hashlib.sha256(b"data").hexdigest()},
        }

    def generate_presigned_url(self, operation, Params, ExpiresIn):
        assert operation == "get_object"
        assert ExpiresIn == 14_400
        return f"https://example.invalid/{Params['Bucket']}/{Params['Key']}?signed"


class _UploadClient:
    class _ClientError(RuntimeError):
        response = {"Error": {"Code": "404"}}

    class exceptions:
        pass

    exceptions.ClientError = _ClientError

    def __init__(self, digest):
        self.digest = digest
        self.uploaded = None

    def head_object(self, Bucket, Key):
        if self.uploaded is None:
            raise self.exceptions.ClientError
        return {
            "ContentLength": self.uploaded["ContentLength"],
            "Metadata": {"sha256": self.digest},
        }

    def put_object(self, **request):
        request["Body"] = request["Body"].read()
        self.uploaded = request


def test_file_slice_is_bounded_and_seekable(tmp_path: Path):
    source = tmp_path / "source"
    source.write_bytes(b"0123456789")

    with FileSlice(source, offset=2, length=4) as raw:
        buffered = memoryview(bytearray(8))
        assert raw.readinto(buffered) == 4
        assert bytes(buffered[:4]) == b"2345"
        assert raw.readinto(buffered) == 0
        assert raw.seek(1) == 1
        assert raw.readinto(buffered) == 3
        assert bytes(buffered[:3]) == b"345"


def test_presigned_runtime_manifest_omits_local_source():
    digest = hashlib.sha256(b"data").hexdigest()
    plan = {
        "schema_version": 1,
        "artifacts": [
            {
                "name": "artifact",
                "source": "/private/local/path",
                "destination": "/workspace/data/artifact",
                "mode": "file",
                "bytes": 4,
                "sha256": digest,
                "parts": [
                    {
                        "index": 0,
                        "offset": 0,
                        "bytes": 4,
                        "sha256": digest,
                        "key": "run/artifact/part-00000",
                    }
                ],
            }
        ],
    }

    runtime = presign_plan(plan, _FakeClient(), "private-bucket", 14_400)

    assert "source" not in runtime["artifacts"][0]
    assert runtime["artifacts"][0]["parts"][0]["url"].endswith("?signed")
    assert runtime["credential_policy"]["long_lived_credential_on_vast"] is False


def test_r2_upload_can_omit_unsupported_sse_header(tmp_path: Path):
    source = tmp_path / "source"
    source.write_bytes(b"data")
    digest = hashlib.sha256(b"data").hexdigest()
    client = _UploadClient(digest)
    artifact = {"name": "artifact", "source": str(source)}
    part = {"index": 0, "offset": 0, "bytes": 4, "sha256": digest, "key": "run/part"}

    assert upload_part(client, "private-bucket", artifact, part) == "uploaded"
    assert client.uploaded["Body"] == b"data"
    assert "ServerSideEncryption" not in client.uploaded


def test_explicit_aws_sse_header_is_preserved(tmp_path: Path):
    source = tmp_path / "source"
    source.write_bytes(b"data")
    digest = hashlib.sha256(b"data").hexdigest()
    client = _UploadClient(digest)
    artifact = {"name": "artifact", "source": str(source)}
    part = {"index": 0, "offset": 0, "bytes": 4, "sha256": digest, "key": "run/part"}

    upload_part(client, "private-bucket", artifact, part, "AES256")

    assert client.uploaded["ServerSideEncryption"] == "AES256"


def test_verify_plan_heads_every_object_and_reports_safe_totals():
    digest = hashlib.sha256(b"data").hexdigest()
    plan = {
        "artifacts": [
            {
                "name": "artifact",
                "parts": [
                    {
                        "index": 0,
                        "bytes": 4,
                        "sha256": digest,
                        "key": "run/artifact/part-00000",
                    }
                ],
            }
        ]
    }

    result = verify_plan(plan, _FakeClient(), "private-bucket", workers=2)

    assert result == {
        "ok": True,
        "object_count": 1,
        "total_bytes": 4,
        "verified_objects": 1,
        "failures": [],
    }


def test_mode_600_credentials_file_is_parsed_without_shell_evaluation(tmp_path: Path):
    credentials = tmp_path / "r2.env"
    values = {
        "R2_ENDPOINT_URL": "https://account.invalid",
        "R2_BUCKET": "private",
        "AWS_ACCESS_KEY_ID": "id",
        "AWS_SECRET_ACCESS_KEY": "secret",
        "AWS_REGION": "auto",
    }
    credentials.write_text(
        "".join(f"{key}={json.dumps(value)}\n" for key, value in values.items()),
        encoding="utf-8",
    )
    credentials.chmod(0o600)

    loaded = load_credentials(credentials)

    assert stat.S_IMODE(credentials.stat().st_mode) == 0o600
    assert loaded.bucket == "private"
    assert loaded.region == "auto"


def test_verify_parser_does_not_require_presign_output():
    args = build_parser().parse_args(
        [
            "verify",
            "--plan",
            "transfer-plan.json",
            "--credentials-file",
            "r2.env",
        ]
    )

    assert args.command == "verify"
    assert not hasattr(args, "output")


def test_custom_endpoint_is_forwarded_without_credentials(monkeypatch):
    calls = []
    fake_boto3 = SimpleNamespace(client=lambda *args, **kwargs: calls.append((args, kwargs)) or object())
    monkeypatch.setitem(sys.modules, "boto3", fake_boto3)

    _client("auto", "https://account-id.r2.cloudflarestorage.com/")

    assert calls == [
        (
            ("s3",),
            {
                "region_name": "auto",
                "endpoint_url": "https://account-id.r2.cloudflarestorage.com",
            },
        )
    ]


@pytest.mark.parametrize(
    "endpoint",
    (
        "http://account-id.r2.cloudflarestorage.com",
        "https://user:password@example.invalid",
        "not-a-url",
    ),
)
def test_custom_endpoint_rejects_insecure_or_embedded_credentials(monkeypatch, endpoint):
    monkeypatch.setitem(sys.modules, "boto3", SimpleNamespace(client=lambda *args, **kwargs: object()))

    with pytest.raises(ValueError, match="HTTPS origin"):
        _client("auto", endpoint)
