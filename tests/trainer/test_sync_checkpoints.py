from pathlib import Path

import pytest

from scripts.sync_checkpoints import parse_remote, read_completed_step


def test_parse_remote_requires_specific_absolute_path():
    remote = parse_remote("checkpoint@lab.example:/srv/s2cs/run-a")

    assert remote.host == "checkpoint@lab.example"
    assert str(remote.root) == "/srv/s2cs/run-a"

    for invalid in (
        "host:relative",
        "host:/",
        "host:/srv/../tmp",
        "/srv/checkpoints",
        "-oProxyCommand=x:/srv/run",
        "host:/srv/bad path",
    ):
        with pytest.raises(ValueError):
            parse_remote(invalid)


def test_read_completed_step_accepts_both_verl_marker_forms(tmp_path: Path):
    marker = tmp_path / "latest_checkpointed_iteration.txt"

    marker.write_text("20\n", encoding="utf-8")
    assert read_completed_step(marker) == 20

    marker.write_text("global_step_40\n", encoding="utf-8")
    assert read_completed_step(marker) == 40


def test_read_completed_step_rejects_partial_or_malformed_marker(tmp_path: Path):
    marker = tmp_path / "latest_checkpointed_iteration.txt"

    marker.write_text("step=20\n", encoding="utf-8")
    with pytest.raises(ValueError, match="invalid checkpoint marker"):
        read_completed_step(marker)
