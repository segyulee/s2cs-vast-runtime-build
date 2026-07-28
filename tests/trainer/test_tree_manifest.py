from pathlib import Path

from scripts.tree_manifest import create, verify


def test_tree_manifest_round_trip_and_detects_changes(tmp_path: Path):
    root = tmp_path / "artifacts"
    root.mkdir()
    (root / "a.txt").write_text("alpha", encoding="utf-8")
    nested = root / "nested"
    nested.mkdir()
    (nested / "b.bin").write_bytes(b"\x00\x01")
    manifest = root / ".s2cs-tree-manifest.json"

    create(root, manifest, ["a.txt", "nested"])
    assert verify(root, manifest, exact=True) == []

    (nested / "b.bin").write_bytes(b"\x02")
    assert verify(root, manifest, exact=True) == ["size mismatch: nested/b.bin"]
