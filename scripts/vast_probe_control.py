#!/usr/bin/env python3
"""Start and forcibly reap the approved disposable Vast transfer probe."""

from __future__ import annotations

import argparse
import ast
import json
import os
import stat
import subprocess
import sys
import time
import urllib.request
from datetime import UTC, datetime
from pathlib import Path

OFFER_ID = 28_705_536
MACHINE_ID = 48_274
DISK_GB = 50
MAX_SECONDS = 930
WATCHDOG_SECONDS = 870
MAX_USD = 0.60
PRIOR_ELAPSED_SECONDS = 261.1
PRIOR_COST_USD = 0.1271
IMAGE = "vastai/base-image:cuda-12.9.1-auto@sha256:f86e3db6af180ce29a63f26fb8ef6a8d88c0b3e1231f6679c802f71221868b64"
SEARCH_URL = "https://console.vast.ai/api/v0/bundles/"
DEFAULT_STATE = Path("/mnt/DATA0/segyu/s2cs-vast-staging/vast-probe-state.json")
DEFAULT_LOG = Path("/mnt/DATA0/segyu/s2cs-vast-staging/vast-probe-watchdog.log")
DEFAULT_CLI = Path("/mnt/DATA0/segyu/s2cs-vast-4xpro6000-venv/bin/vastai")
DEFAULT_KEY = Path("~/.config/vastai/vast_api_key")


def _validate_key(path: Path) -> None:
    path = path.expanduser().resolve()
    if stat.S_IMODE(path.stat().st_mode) != 0o600 or path.stat().st_size == 0:
        raise RuntimeError(f"Vast credential must be a non-empty mode-600 file: {path}")


def _offer() -> tuple[dict, float]:
    payload = {
        "limit": 10,
        "type": "on-demand",
        "ask_contract_id": {"eq": OFFER_ID},
        "datacenter": {"eq": True},
    }
    request = urllib.request.Request(
        SEARCH_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        offers = json.load(response).get("offers", [])
    if len(offers) != 1:
        raise RuntimeError("approved target offer is unavailable")
    offer = offers[0]
    hourly = float(offer["dph_base"]) + DISK_GB * float(offer.get("storage_cost", 0)) / (30 * 24)
    gpu = str(offer.get("gpu_name", "")).upper().replace("_", " ")
    checks = (
        offer.get("rentable") is True,
        offer.get("rented") is False,
        offer.get("machine_id") == MACHINE_ID,
        offer.get("num_gpus") == 1,
        "PRO 6000" in gpu,
        float(offer.get("gpu_ram", 0)) >= 90 * 1024,
        "Texas" in str(offer.get("geolocation", "")),
        float(offer.get("reliability", 0)) >= 0.995,
        PRIOR_COST_USD + hourly * MAX_SECONDS / 3600 <= MAX_USD,
    )
    if not all(checks):
        raise RuntimeError("approved target offer no longer satisfies the hard gates")
    return offer, hourly


def _cli(cli: Path, *arguments: str, check: bool = True) -> subprocess.CompletedProcess:
    return subprocess.run(
        [str(cli), *arguments, "--raw"],
        check=check,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )


def _parse_mapping(text: str) -> dict:
    try:
        value = json.loads(text)
    except json.JSONDecodeError:
        value = ast.literal_eval(text)
    if not isinstance(value, dict):
        raise RuntimeError("Vast CLI returned an unexpected response")
    return value


def _atomic_json(path: Path, value: dict) -> None:
    path = path.expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")
    os.chmod(temporary, 0o600)
    os.replace(temporary, path)


def start(cli: Path, key_file: Path, state_path: Path, log_path: Path) -> dict:
    _validate_key(key_file)
    offer, hourly = _offer()
    onstart = (
        "apt-get update -qq && "
        "DEBIAN_FRONTEND=noninteractive apt-get install -y -qq fio openssh-client && "
        "touch /tmp/s2cs-probe-ready"
    )
    created = _cli(
        cli,
        "create",
        "instance",
        str(OFFER_ID),
        "--image",
        IMAGE,
        "--disk",
        str(DISK_GB),
        "--label",
        "s2cs-r2-4gib-probe",
        "--ssh",
        "--direct",
        "--cancel-unavail",
        "--onstart-cmd",
        onstart,
    )
    response = _parse_mapping(created.stdout)
    if not response.get("success") or not response.get("new_contract"):
        raise RuntimeError("Vast did not create the probe instance")
    now = time.time()
    state = {
        "instance_id": int(response["new_contract"]),
        "offer_id": OFFER_ID,
        "machine_id": offer["machine_id"],
        "created_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "created_at_epoch": now,
        "watchdog_deadline_epoch": now + WATCHDOG_SECONDS,
        "hard_deadline_epoch": now + MAX_SECONDS,
        "hourly_usd_with_50gb": hourly,
        "maximum_authorized_usd": MAX_USD,
        "prior_elapsed_seconds": PRIOR_ELAPSED_SECONDS,
        "prior_cost_usd": PRIOR_COST_USD,
        "destroyed": False,
    }
    _atomic_json(state_path, state)
    log_path = log_path.expanduser().resolve()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab", buffering=0) as log:
        subprocess.Popen(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "watchdog",
                "--state",
                str(state_path.expanduser().resolve()),
                "--cli",
                str(cli),
                "--key-file",
                str(key_file),
            ],
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=log,
            start_new_session=True,
            close_fds=True,
        )
    return {
        "ok": True,
        "instance_id": state["instance_id"],
        "offer_id": OFFER_ID,
        "machine_id": MACHINE_ID,
        "hourly_usd_with_50gb": round(hourly, 4),
        "maximum_second_instance_usd": round(hourly * MAX_SECONDS / 3600, 4),
        "maximum_cumulative_usd": round(PRIOR_COST_USD + hourly * MAX_SECONDS / 3600, 4),
        "maximum_cumulative_minutes": round((PRIOR_ELAPSED_SECONDS + MAX_SECONDS) / 60, 2),
        "watchdog_minutes": WATCHDOG_SECONDS // 60,
    }


def _instance_present(cli: Path, instance_id: int) -> bool:
    shown = _cli(cli, "show", "instances", check=False)
    if shown.returncode != 0:
        return True
    try:
        instances = json.loads(shown.stdout)
    except json.JSONDecodeError:
        return True
    return any(int(item.get("id", -1)) == instance_id for item in instances)


def destroy(cli: Path, key_file: Path, state_path: Path) -> dict:
    _validate_key(key_file)
    state_path = state_path.expanduser().resolve()
    state = json.loads(state_path.read_text(encoding="utf-8"))
    instance_id = int(state["instance_id"])
    if _instance_present(cli, instance_id):
        _cli(cli, "destroy", "instance", str(instance_id), "--yes", check=False)
    for _ in range(12):
        if not _instance_present(cli, instance_id):
            state["destroyed"] = True
            state["destroyed_at_utc"] = datetime.now(UTC).isoformat(timespec="seconds")
            state["elapsed_seconds"] = round(time.time() - float(state["created_at_epoch"]), 1)
            state["estimated_vast_cost_usd"] = round(
                float(state["hourly_usd_with_50gb"]) * state["elapsed_seconds"] / 3600,
                4,
            )
            state["estimated_cumulative_vast_cost_usd"] = round(
                float(state.get("prior_cost_usd", 0)) + state["estimated_vast_cost_usd"],
                4,
            )
            _atomic_json(state_path, state)
            return {
                "ok": True,
                "instance_id": instance_id,
                "destroyed": True,
                "elapsed_seconds": state["elapsed_seconds"],
                "estimated_vast_cost_usd": state["estimated_vast_cost_usd"],
                "estimated_cumulative_vast_cost_usd": state["estimated_cumulative_vast_cost_usd"],
            }
        time.sleep(5)
    raise RuntimeError("Vast instance deletion was not confirmed")


def watchdog(cli: Path, key_file: Path, state_path: Path) -> dict:
    state = json.loads(state_path.expanduser().resolve().read_text(encoding="utf-8"))
    while time.time() < float(state["watchdog_deadline_epoch"]):
        time.sleep(min(30, max(1, float(state["watchdog_deadline_epoch"]) - time.time())))
    result = destroy(cli, key_file, state_path)
    print(json.dumps({"watchdog": result}, sort_keys=True), flush=True)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for command in ("start", "destroy", "watchdog"):
        subparser = subparsers.add_parser(command)
        subparser.add_argument("--state", type=Path, default=DEFAULT_STATE)
        subparser.add_argument("--cli", type=Path, default=DEFAULT_CLI)
        subparser.add_argument("--key-file", type=Path, default=DEFAULT_KEY)
        if command == "start":
            subparser.add_argument("--log", type=Path, default=DEFAULT_LOG)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.command == "start":
        result = start(args.cli, args.key_file, args.state, args.log)
    elif args.command == "destroy":
        result = destroy(args.cli, args.key_file, args.state)
    else:
        result = watchdog(args.cli, args.key_file, args.state)
    print(json.dumps(result, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
