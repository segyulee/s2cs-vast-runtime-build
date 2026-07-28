#!/usr/bin/env python3
"""Revalidate Vast offer 45028032 immediately before renting it."""

from __future__ import annotations

import json
import urllib.request

OFFER_ID = 45_028_032
SEARCH_URL = "https://console.vast.ai/api/v0/bundles/"


def validate_offer(offer: dict) -> list[str]:
    errors = []
    checks = (
        (offer.get("id") == OFFER_ID, f"offer id differs: {offer.get('id')!r}"),
        (offer.get("rentable") is True, "offer is no longer rentable"),
        (offer.get("rented") is False, "offer is already rented"),
        (offer.get("verification") == "verified", "host is not verified"),
        (offer.get("gpu_name") == "RTX 5090", f"GPU differs: {offer.get('gpu_name')!r}"),
        (offer.get("num_gpus") == 8, f"GPU count differs: {offer.get('num_gpus')!r}"),
        (offer.get("gpu_ram", 0) >= 32_000, "GPU memory is below 32,000 MiB"),
        (offer.get("cpu_cores_effective", 0) >= 128, "effective CPU count is below 128"),
        (offer.get("cpu_ram", 0) >= 700 * 1024, "host RAM is below 700 GiB"),
        (offer.get("disk_space", 0) >= 500, "host cannot allocate the planned 500 GB disk"),
        (offer.get("reliability", 0) >= 0.99, "host reliability is below 99%"),
        (offer.get("compute_cap", 0) >= 1200, "GPU compute capability is below Blackwell SM120"),
    )
    for condition, message in checks:
        if not condition:
            errors.append(message)
    return errors


def main() -> int:
    payload = json.dumps(
        {
            "limit": 10,
            "type": "on-demand",
            "ask_contract_id": {"eq": OFFER_ID},
        }
    ).encode()
    request = urllib.request.Request(
        SEARCH_URL,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=20) as response:
        offers = json.loads(response.read()).get("offers", [])
    if not offers:
        print(json.dumps({"ok": False, "errors": ["offer was not returned by the marketplace"]}, indent=2))
        return 1

    offer = offers[0]
    errors = validate_offer(offer)
    storage_hourly = 500 * float(offer.get("storage_cost", 0)) / (30 * 24)
    summary = {
        "ok": not errors,
        "offer_id": offer.get("id"),
        "rentable": offer.get("rentable"),
        "rented": offer.get("rented"),
        "gpu": f"{offer.get('num_gpus')}× {offer.get('gpu_name')}",
        "gpu_ram_mib": offer.get("gpu_ram"),
        "cpu_cores_effective": offer.get("cpu_cores_effective"),
        "ram_gib": round(float(offer.get("cpu_ram", 0)) / 1024, 1),
        "disk_available_gb": offer.get("disk_space"),
        "reliability": offer.get("reliability"),
        "compute_usd_per_hour": offer.get("dph_base"),
        "estimated_usd_per_hour_with_500gb": round(float(offer.get("dph_base", 0)) + storage_hourly, 4),
        "errors": errors,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return int(bool(errors))


if __name__ == "__main__":
    raise SystemExit(main())
