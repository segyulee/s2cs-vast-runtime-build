"""Make the vendored verl fork importable as `verl` for trainer tests.

The fork is vendored (gitignored) by `vendor_setup.sh`, not pip-installed into
the dev venv. For unit tests we only need `verl.tools.*`, which imports cleanly
with `tensordict` + `omegaconf` (in the `trainer` group) against the venv
torch. So we add the vendored path here.
"""

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[2]
_VENDOR = _ROOT / "src" / "s2cs" / "trainer" / "vendor" / "verl_patched"
if _VENDOR.is_dir() and str(_VENDOR) not in sys.path:
    sys.path.insert(0, str(_VENDOR))
if str(_ROOT) in sys.path:
    sys.path.remove(str(_ROOT))
sys.path.insert(0, str(_ROOT))
