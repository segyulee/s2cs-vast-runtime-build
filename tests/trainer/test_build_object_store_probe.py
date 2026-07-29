import hashlib
from pathlib import Path

import pytest

from scripts.build_object_store_probe import build_probe_plan, hash_prefix_parts


def test_probe_plan_uses_only_requested_prefix(tmp_path: Path):
    source = tmp_path / "snapshot.tar.zst"
    source.write_bytes(b"abcdefghijkl")

    plan = build_probe_plan(source, total_bytes=8, part_bytes=2, prefix="private/probe")

    artifact = plan["artifacts"][0]
    assert artifact["bytes"] == 8
    assert artifact["sha256"] == hashlib.sha256(b"abcdefgh").hexdigest()
    assert [part["sha256"] for part in artifact["parts"]] == [
        hashlib.sha256(part).hexdigest() for part in (b"ab", b"cd", b"ef", b"gh")
    ]
    assert artifact["parts"][-1]["key"] == "private/probe/snapshot-prefix/part-00003"


@pytest.mark.parametrize("total,part", ((0, 2), (8, 0), (7, 2)))
def test_probe_sizes_must_be_positive_and_even(tmp_path: Path, total: int, part: int):
    source = tmp_path / "snapshot"
    source.write_bytes(b"abcdefgh")

    with pytest.raises(ValueError, match="probe sizes"):
        hash_prefix_parts(source, total, part)
