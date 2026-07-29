#!/usr/bin/env python3
"""Fail closed unless the Milvus process owns only expected loopback listeners."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Final

LOOPBACK_HOST: Final = "127.0.0.1"
EXPECTED_PORTS: Final = frozenset({9091, 19529, 19530, 21123, 21124, 22125, 22222})
LISTEN_STATE: Final = "0A"
DEFAULT_STARTUP_TIMEOUT_SECONDS: Final = 180.0
DEFAULT_POLL_INTERVAL_SECONDS: Final = 0.25


@dataclass(frozen=True, order=True)
class Listener:
    host: str
    port: int
    inode: int


def _decode_proc_address(encoded: str, family: int) -> str:
    raw = bytes.fromhex(encoded)
    if family == socket.AF_INET:
        if len(raw) != 4:
            raise ValueError("invalid IPv4 address length")
        packed = raw[::-1]
    elif family == socket.AF_INET6:
        if len(raw) != 16:
            raise ValueError("invalid IPv6 address length")
        # Linux renders each 32-bit word in host byte order in /proc/net/tcp6.
        packed = b"".join(raw[offset : offset + 4][::-1] for offset in range(0, 16, 4))
    else:
        raise ValueError(f"unsupported address family: {family}")
    return socket.inet_ntop(family, packed)


def _parse_tcp_table(table: str, family: int) -> dict[int, Listener]:
    listeners: dict[int, Listener] = {}
    for line in table.splitlines()[1:]:
        fields = line.split()
        if len(fields) < 10 or fields[3] != LISTEN_STATE:
            continue
        address_hex, port_hex = fields[1].split(":", maxsplit=1)
        inode = int(fields[9])
        listeners[inode] = Listener(
            host=_decode_proc_address(address_hex, family),
            port=int(port_hex, 16),
            inode=inode,
        )
    return listeners


def _owned_socket_inodes(pid: int, proc_root: Path = Path("/proc")) -> set[int]:
    inodes: set[int] = set()
    for descriptor in (proc_root / str(pid) / "fd").iterdir():
        try:
            target = os.readlink(descriptor)
        except FileNotFoundError:
            continue
        if target.startswith("socket:[") and target.endswith("]"):
            inodes.add(int(target.removeprefix("socket:[").removesuffix("]")))
    return inodes


def _owned_tcp_listeners(
    pid: int,
    proc_root: Path = Path("/proc"),
) -> frozenset[Listener]:
    owned = _owned_socket_inodes(pid, proc_root)
    listeners: dict[int, Listener] = {}
    for filename, family in (("tcp", socket.AF_INET), ("tcp6", socket.AF_INET6)):
        table = (proc_root / str(pid) / "net" / filename).read_text(encoding="ascii")
        listeners.update(_parse_tcp_table(table, family))
    return frozenset(listener for inode, listener in listeners.items() if inode in owned)


def _validate_listeners(
    listeners: frozenset[Listener],
    *,
    require_complete: bool,
) -> tuple[bool, str | None]:
    for listener in listeners:
        if listener.host != LOOPBACK_HOST:
            return False, f"non-loopback Milvus listener: {listener.host}:{listener.port}"
        if listener.port not in EXPECTED_PORTS:
            return False, f"unexpected Milvus listener: {listener.host}:{listener.port}"

    ports = {listener.port for listener in listeners}
    if len(ports) != len(listeners):
        return False, "duplicate Milvus listener port"
    missing = EXPECTED_PORTS - ports
    if missing:
        if require_complete:
            return False, f"Milvus listeners disappeared: {sorted(missing)}"
        return False, None
    return True, None


def _pid_is_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


def _publish_ready_file(path: Path, pid: int) -> None:
    if path.exists() or path.is_symlink():
        raise FileExistsError(f"refusing to replace existing ready file: {path}")
    payload = {
        "host": LOOPBACK_HOST,
        "pid": pid,
        "ports": sorted(EXPECTED_PORTS),
        "verified_at_unix": int(time.time()),
    }
    descriptor, temporary_name = tempfile.mkstemp(
        dir=path.parent,
        prefix=f".{path.name}.",
    )
    temporary = Path(temporary_name)
    try:
        os.fchmod(descriptor, 0o600)
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, separators=(",", ":"), sort_keys=True)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def guard(
    pid: int,
    ready_file: Path,
    *,
    startup_timeout: float = DEFAULT_STARTUP_TIMEOUT_SECONDS,
    poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    proc_root: Path = Path("/proc"),
) -> None:
    deadline = time.monotonic() + startup_timeout
    ready = False
    while True:
        if not _pid_is_alive(pid):
            raise RuntimeError("Milvus exited before or during loopback validation")
        try:
            listeners = _owned_tcp_listeners(pid, proc_root)
        except FileNotFoundError:
            if time.monotonic() >= deadline:
                raise RuntimeError("Milvus procfs entries did not become available")
            time.sleep(poll_interval)
            continue

        complete, violation = _validate_listeners(
            listeners,
            require_complete=ready,
        )
        if violation is not None:
            raise RuntimeError(violation)
        if not ready and complete:
            _publish_ready_file(ready_file, pid)
            ready = True
        if not ready and time.monotonic() >= deadline:
            present = sorted(listener.port for listener in listeners)
            raise RuntimeError(f"Milvus listener startup timeout; present ports: {present}")
        time.sleep(poll_interval)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--ready-file", required=True, type=Path)
    parser.add_argument(
        "--startup-timeout",
        default=DEFAULT_STARTUP_TIMEOUT_SECONDS,
        type=float,
    )
    parser.add_argument(
        "--poll-interval",
        default=DEFAULT_POLL_INTERVAL_SECONDS,
        type=float,
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    if args.pid <= 1:
        raise SystemExit("Milvus PID must be greater than 1")
    if not args.ready_file.is_absolute():
        raise SystemExit("ready file path must be absolute")
    if args.startup_timeout <= 0 or args.poll_interval <= 0:
        raise SystemExit("timeouts must be positive")
    try:
        guard(
            args.pid,
            args.ready_file,
            startup_timeout=args.startup_timeout,
            poll_interval=args.poll_interval,
        )
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"Milvus loopback guard failed: {exc}", file=sys.stderr)
        return 70
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
