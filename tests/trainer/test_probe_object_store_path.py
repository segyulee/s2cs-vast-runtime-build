from scripts.probe_object_store_path import assess


def test_probe_passes_only_when_every_gate_passes():
    assert assess(220, 0.4, 1_500, 200, 150, 2, 800) == ("PASS", [])


def test_probe_is_marginal_between_abort_and_target_rates():
    verdict, reasons = assess(175, 0.4, 1_500, 200, 150, 2, 800)

    assert verdict == "MARGINAL"
    assert "below target" in reasons[0]


def test_probe_is_no_go_below_abort_rate_or_on_disk_failure():
    assert assess(149, 0.4, 1_500, 200, 150, 2, 800)[0] == "NO_GO"
    assert assess(220, 0.4, 700, 200, 150, 2, 800)[0] == "NO_GO"
