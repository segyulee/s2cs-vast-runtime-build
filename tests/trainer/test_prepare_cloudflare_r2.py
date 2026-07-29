import hashlib
import stat
from pathlib import Path

import pytest

from scripts.prepare_cloudflare_r2 import _read_secret, _write_runtime_credentials


def test_secret_file_requires_mode_600(tmp_path: Path):
    path = tmp_path / "token"
    path.write_text("secret\n", encoding="utf-8")
    path.chmod(0o644)

    with pytest.raises(RuntimeError, match="mode 600"):
        _read_secret(path)


def test_runtime_credentials_are_derived_without_plain_parent_token(tmp_path: Path):
    output = tmp_path / "runtime.env"

    _write_runtime_credentials(output, "a" * 32, "b" * 32, "parent-token", "private-bucket")

    text = output.read_text(encoding="utf-8")
    assert stat.S_IMODE(output.stat().st_mode) == 0o600
    assert "parent-token" not in text
    assert hashlib.sha256(b"parent-token").hexdigest() in text
