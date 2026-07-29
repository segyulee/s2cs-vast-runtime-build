from scripts.vast_probe_control import (
    MAX_SECONDS,
    MAX_USD,
    PRIOR_COST_USD,
    PRIOR_ELAPSED_SECONDS,
    WATCHDOG_SECONDS,
)


def test_watchdog_precedes_hard_cost_cap():
    assert WATCHDOG_SECONDS < MAX_SECONDS
    assert PRIOR_ELAPSED_SECONDS + MAX_SECONDS < 20 * 60
    assert PRIOR_COST_USD < MAX_USD
    assert MAX_USD == 0.60
