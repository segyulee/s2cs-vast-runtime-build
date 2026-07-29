from scripts.check_vast_offer import OFFER_ID, alternative_offers, validate_offer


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


def test_selected_offer_must_fit_planned_disk():
    offer = _offer()
    offer["disk_space"] = 699

    assert validate_offer(offer) == ["host cannot allocate the planned 700 GB disk"]


def test_alternatives_keep_only_drop_in_hardware_and_sort_by_total_price():
    cheap = {
        **_offer(),
        "id": 1,
        "cpu_ram": 1024 * 800,
        "dph_base": 4.0,
        "storage_cost": 0.2,
    }
    expensive = {**cheap, "id": 2, "dph_base": 5.0}
    too_little_ram = {**cheap, "id": 3, "cpu_ram": 1024 * 699}

    alternatives = alternative_offers([expensive, too_little_ram, cheap])

    assert [offer["offer_id"] for offer in alternatives] == [1, 2]
