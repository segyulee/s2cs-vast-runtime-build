from scripts.check_vast_offer import OFFER_ID, validate_offer


def _offer():
    return {
        "id": OFFER_ID,
        "rentable": True,
        "rented": False,
        "verification": "verified",
        "gpu_name": "RTX 5090",
        "num_gpus": 8,
        "gpu_ram": 32607,
        "cpu_cores_effective": 192,
        "cpu_ram": 773644,
        "disk_space": 2125.5,
        "reliability": 0.9985,
        "compute_cap": 1200,
    }


def test_selected_offer_contract():
    assert validate_offer(_offer()) == []


def test_selected_offer_must_still_be_rentable():
    offer = _offer()
    offer["rentable"] = False

    assert validate_offer(offer) == ["offer is no longer rentable"]
