#!/usr/bin/env python3
"""Revalidate a four-GPU RTX PRO 6000 Vast offer without renting it."""

from __future__ import annotations

import argparse
import json
import urllib.request
from datetime import UTC, datetime

DEFAULT_OFFER_ID = 28_705_524
DEFAULT_MACHINE_ID = 48_274
PREFERRED_TARGETS = (
    (28_705_524, 48_274),
    (32_092_408, 56_389),
)
SEARCH_URL = "https://console.vast.ai/api/v0/bundles/"
DISK_GB = 700
MAX_TOTAL_USD_PER_HOUR = 7.25


def hourly_with_storage(offer: dict, disk_gb: int = DISK_GB) -> float:
    storage_hourly = disk_gb * float(offer.get("storage_cost", 0)) / (30 * 24)
    return float(offer.get("dph_base", 0)) + storage_hourly


def _is_exact_pro6000(gpu_name: object) -> bool:
    normalized = " ".join(str(gpu_name or "").upper().replace("_", " ").split())
    return normalized in {
        "RTX PRO 6000",
        "NVIDIA RTX PRO 6000",
        "RTX PRO 6000 S",
        "RTX PRO 6000 BLACKWELL SERVER EDITION",
        "NVIDIA RTX PRO 6000 BLACKWELL SERVER EDITION",
    }


def validate_offer(
    offer: dict,
    offer_id: int = DEFAULT_OFFER_ID,
    machine_id: int | None = None,
) -> list[str]:
    gpu_name = str(offer.get("gpu_name", "")).upper().replace("_", " ")
    checks = (
        (offer.get("id") == offer_id, f"offer id differs: {offer.get('id')!r}"),
        (
            machine_id is None or offer.get("machine_id") == machine_id,
            f"machine id differs: {offer.get('machine_id')!r}",
        ),
        (offer.get("rentable") is True, "offer is no longer rentable"),
        (offer.get("rented") is False, "offer is already rented"),
        (offer.get("verification") == "verified", "host is not verified"),
        (_is_exact_pro6000(gpu_name), f"GPU differs: {offer.get('gpu_name')!r}"),
        (offer.get("num_gpus") == 4, f"GPU count differs: {offer.get('num_gpus')!r}"),
        (float(offer.get("gpu_ram", 0)) >= 90 * 1024, "GPU memory is below 90 GiB"),
        (float(offer.get("cpu_cores_effective", 0)) >= 128, "effective CPU count is below 128"),
        (float(offer.get("cpu_ram", 0)) >= 480 * 1024, "host RAM is below 480 GiB"),
        (float(offer.get("disk_space", 0)) >= DISK_GB, f"host cannot allocate {DISK_GB} GB"),
        (float(offer.get("reliability", 0)) >= 0.995, "host reliability is below 99.5%"),
        (float(offer.get("inet_down", 0)) >= 2_500, "advertised download is below 2.5 Gbps"),
        (float(offer.get("disk_bw", 0)) >= 4_000, "measured disk bandwidth is below 4 GB/s"),
        (
            hourly_with_storage(offer) <= MAX_TOTAL_USD_PER_HOUR,
            f"700 GB total rate exceeds ${MAX_TOTAL_USD_PER_HOUR:.2f}/h",
        ),
    )
    return [message for condition, message in checks if not condition]


def _search(payload: dict) -> list[dict]:
    request = urllib.request.Request(
        SEARCH_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        return json.loads(response.read()).get("offers", [])


def summarize(offer: dict) -> dict[str, object]:
    return {
        "offer_id": offer.get("id"),
        "machine_id": offer.get("machine_id"),
        "gpu": f"{offer.get('num_gpus')}× {offer.get('gpu_name')}",
        "gpu_ram_mib": offer.get("gpu_ram"),
        "location": offer.get("geolocation"),
        "verified": offer.get("verification") == "verified",
        "reliability": offer.get("reliability"),
        "cpu_cores_effective": offer.get("cpu_cores_effective"),
        "ram_gib": round(float(offer.get("cpu_ram", 0)) / 1024, 1),
        "disk_available_gb": offer.get("disk_space"),
        "disk_read_mb_s": offer.get("disk_bw"),
        "inet_down_mbps": offer.get("inet_down"),
        "inet_up_mbps": offer.get("inet_up"),
        "compute_usd_per_hour": offer.get("dph_base"),
        f"estimated_usd_per_hour_with_{DISK_GB}gb": round(hourly_with_storage(offer), 4),
        "rentable": offer.get("rentable"),
        "rented": offer.get("rented"),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offer-id", type=int)
    parser.add_argument("--machine-id", type=int)
    return parser


def _query_offer(offer_id: int) -> dict | None:
    offers = _search(
        {
            "limit": 10,
            "type": "on-demand",
            "ask_contract_id": {"eq": offer_id},
        }
    )
    return next((offer for offer in offers if offer.get("id") == offer_id), None)


def audit_preferred_offers() -> dict:
    checked_at = datetime.now(UTC).isoformat(timespec="seconds")
    preferred = []
    selected = None
    for priority, (offer_id, machine_id) in enumerate(PREFERRED_TARGETS, 1):
        offer = _query_offer(offer_id)
        if offer is None:
            result = {
                "priority": priority,
                "offer_id": offer_id,
                "machine_id": machine_id,
                "ok": False,
                "errors": ["offer was not returned by the public marketplace"],
            }
        else:
            errors = validate_offer(offer, offer_id, machine_id)
            result = {
                "priority": priority,
                "ok": not errors,
                **summarize(offer),
                "errors": errors,
            }
            if selected is None and not errors:
                selected = result
        preferred.append(result)

    alternatives = []
    if selected is None:
        candidates = _search(
            {
                "limit": 100,
                "type": "on-demand",
                "num_gpus": {"eq": 4},
                "rentable": {"eq": True},
                "verification": {"eq": "verified"},
                "reliability": {"gte": 0.995},
                "disk_space": {"gte": DISK_GB},
            }
        )
        valid = []
        preferred_ids = {offer_id for offer_id, _machine_id in PREFERRED_TARGETS}
        for offer in candidates:
            offer_id = offer.get("id")
            machine_id = offer.get("machine_id")
            if (
                not isinstance(offer_id, int)
                or not isinstance(machine_id, int)
                or offer_id in preferred_ids
                or not _is_exact_pro6000(offer.get("gpu_name"))
            ):
                continue
            errors = validate_offer(
                offer,
                offer_id,
                machine_id,
            )
            if not errors:
                valid.append(offer)
        valid.sort(key=hourly_with_storage)
        alternatives = [{**summarize(offer), "errors": []} for offer in valid[:5]]
        if alternatives:
            selected = alternatives[0]

    return {
        "ok": selected is not None,
        "checked_at_utc": checked_at,
        "policy": "preferred offers in fixed order, then verified exact 4x RTX PRO 6000; no other GPU family",
        "preferred": preferred,
        "alternatives": alternatives,
        "selected": selected,
        "vast_mutations": 0,
    }


def main() -> int:
    args = build_parser().parse_args()
    if args.offer_id is None:
        result = audit_preferred_offers()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return int(not result["ok"])

    offer = _query_offer(args.offer_id)
    if offer is None:
        print(
            json.dumps(
                {
                    "ok": False,
                    "offer_id": args.offer_id,
                    "errors": ["offer was not returned by the public marketplace"],
                    "vast_mutations": 0,
                },
                indent=2,
            )
        )
        return 1

    errors = validate_offer(offer, args.offer_id, args.machine_id)
    result = {
        "ok": not errors,
        "checked_at_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        **summarize(offer),
        "errors": errors,
        "vast_mutations": 0,
    }
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
