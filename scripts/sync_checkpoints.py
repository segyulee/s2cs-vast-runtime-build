#!/usr/bin/env python3
"""Continuously copy completed verl checkpoints to a laboratory server.

Only checkpoints announced by ``latest_checkpointed_iteration.txt`` are sent.
The receiver first gets ``.incoming/global_step_N.partial``; a remote atomic
rename publishes it only after rsync exits successfully.
"""

from __future__ import annotations

import argparse
import json
import re
import shlex
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

_STEP_PATTERN = re.compile(r"(?:global_step_)?([0-9]+)")


@dataclass(frozen=True)
class Remote:
    host: str
    root: PurePosixPath


def parse_remote(value: str) -> Remote:
    host, separator, path = value.partition(":")
    if not separator or not host or not path.startswith("/"):
        raise ValueError("remote must have the form user@host:/absolute/path")
    if not re.fullmatch(r"[A-Za-z0-9._-]+(?:@[A-Za-z0-9._-]+)?", host):
        raise ValueError("remote host contains unsupported characters")
    if any(character.isspace() or ord(character) < 32 for character in path):
        raise ValueError("remote path must not contain whitespace or control characters")
    root = PurePosixPath(path)
    if ".." in root.parts or root == PurePosixPath("/"):
        raise ValueError("remote root must be a specific absolute path without '..'")
    return Remote(host=host, root=root)


def read_completed_step(marker: Path) -> int | None:
    if not marker.is_file():
        return None
    value = marker.read_text(encoding="utf-8").strip()
    match = _STEP_PATTERN.fullmatch(value)
    if not match:
        raise ValueError(f"invalid checkpoint marker {marker}: {value!r}")
    return int(match.group(1))


def _ssh_base(port: int, identity_file: Path | None) -> list[str]:
    command = [
        "ssh",
        "-p",
        str(port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ServerAliveInterval=30",
        "-o",
        "ServerAliveCountMax=4",
    ]
    if identity_file:
        command.extend(["-i", str(identity_file)])
    return command


def _rsync_ssh(port: int, identity_file: Path | None) -> str:
    return shlex.join(_ssh_base(port, identity_file))


def sync_step(
    source_root: Path,
    remote: Remote,
    step: int,
    *,
    port: int,
    identity_file: Path | None,
    bandwidth_mib: int | None,
) -> None:
    source = source_root / f"global_step_{step}"
    if not source.is_dir():
        raise FileNotFoundError(f"checkpoint marker points to a missing directory: {source}")

    incoming_root = remote.root / ".incoming"
    partial = incoming_root / f"global_step_{step}.partial"
    final = remote.root / f"global_step_{step}"
    ssh = _ssh_base(port, identity_file)

    prepare = f"mkdir -p {shlex.quote(str(incoming_root))} {shlex.quote(str(remote.root))}"
    subprocess.run([*ssh, remote.host, prepare], check=True)

    command = [
        "rsync",
        "--archive",
        "--partial",
        "--delay-updates",
        "--protect-args",
        "--human-readable",
        "--info=progress2,stats2",
        "--delete-delay",
        "-e",
        _rsync_ssh(port, identity_file),
    ]
    if bandwidth_mib:
        command.append(f"--bwlimit={bandwidth_mib * 1024}")
    command.extend([f"{source}/", f"{remote.host}:{partial}/"])
    subprocess.run(command, check=True)

    publish = " ".join(
        [
            "set -eu;",
            f"partial={shlex.quote(str(partial))};",
            f"final={shlex.quote(str(final))};",
            'if [ -d "$final" ]; then rm -rf "$partial"; else mv "$partial" "$final"; fi;',
            f"printf '%s\\n' {shlex.quote(str(step))} > {shlex.quote(str(remote.root / '.marker.tmp'))};",
            f"mv {shlex.quote(str(remote.root / '.marker.tmp'))} "
            f"{shlex.quote(str(remote.root / 'latest_checkpointed_iteration.txt'))}",
        ]
    )
    subprocess.run([*ssh, remote.host, publish], check=True)


def _load_last_step(state_file: Path) -> int:
    if not state_file.is_file():
        return -1
    return int(json.loads(state_file.read_text(encoding="utf-8")).get("last_synced_step", -1))


def _save_last_step(state_file: Path, step: int) -> None:
    state_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = state_file.with_suffix(".tmp")
    temporary.write_text(json.dumps({"last_synced_step": step}, indent=2) + "\n", encoding="utf-8")
    temporary.replace(state_file)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--remote", required=True, help="user@host:/absolute/checkpoint/root")
    parser.add_argument("--port", type=int, default=22)
    parser.add_argument("--identity-file", type=Path)
    parser.add_argument("--poll-seconds", type=float, default=30)
    parser.add_argument("--bandwidth-mib", type=int, default=50)
    parser.add_argument("--state-file", type=Path)
    parser.add_argument("--once", action="store_true")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source_root = args.source_root.expanduser().resolve()
    marker = source_root / "latest_checkpointed_iteration.txt"
    state_file = args.state_file or source_root / ".lab-sync-state.json"
    remote = parse_remote(args.remote)
    last_step = _load_last_step(state_file)

    while True:
        step = read_completed_step(marker)
        if step is not None and step > last_step:
            print(f"syncing completed checkpoint global_step_{step}", flush=True)
            sync_step(
                source_root,
                remote,
                step,
                port=args.port,
                identity_file=args.identity_file,
                bandwidth_mib=args.bandwidth_mib,
            )
            _save_last_step(state_file, step)
            last_step = step
            print(f"published global_step_{step} on {remote.host}", flush=True)
        if args.once:
            return 0
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    raise SystemExit(main())
