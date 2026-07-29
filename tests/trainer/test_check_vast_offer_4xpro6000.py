from scripts.check_vast_offer_4xpro6000 import (
    DEFAULT_OFFER_ID,
    hourly_with_storage,
    validate_offer,
)


def _offer(**updates):
    offer = {
        "id": DEFAULT_OFFER_ID,
        "machine_id": 48_274,
        "rentable": True,
        "rented": False,
        "verification": "verified",
        "gpu_name": "RTX PRO 6000 S",
        "num_gpus": 4,
        "gpu_ram": 97_887,
        "cpu_cores_effective": 128,
        "cpu_ram": 515_835,
        "disk_space": 2_584.0,
        "reliability": 0.9976499,
        "inet_down": 18_357.3,
        "disk_bw": 9_423,
        "dph_base": 6.933333333333334,
        "storage_cost": 0.2666666666666666,
    }
    offer.update(updates)
    return offer


def test_target_offer_passes_hard_gates():
    offer = _offer()

    assert validate_offer(offer) == []
    assert round(hourly_with_storage(offer), 4) == 7.1926
    assert validate_offer(offer, machine_id=48_274) == []


def test_offer_rejects_slow_network_and_price_over_cap():
    errors = validate_offer(_offer(inet_down=1_000, dph_base=7.2))

    assert "advertised download is below 2.5 Gbps" in errors
    assert "700 GB total rate exceeds $7.25/h" in errors


def test_offer_rejects_non_pro_or_insufficient_vram():
    errors = validate_offer(_offer(gpu_name="RTX 6000Ada", gpu_ram=49_140))

    assert "GPU differs: 'RTX 6000Ada'" in errors
    assert "GPU memory is below 90 GiB" in errors


def test_preferred_offer_rejects_wrong_machine():
    errors = validate_offer(_offer(machine_id=56_389), machine_id=48_274)

    assert "machine id differs: 56389" in errors
