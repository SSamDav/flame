"""Run any flame/tasklets module with the SDPA shim installed.

    python -m tools.with_sdpa flame.utils.convert_dcp_to_hf --path ... --step -1 ...
    python -m tools.with_sdpa tasklets.evaluate --model-name ... --task multi_recall ...

Needed because the shim is not a package-level patch: `fla.layers.attn` raises at
construction time, so anything that builds a `transformer` or `samba` model -- conversion
and evaluation included, not just training -- has to install the shim first.
"""
from __future__ import annotations

import runpy
import sys

import tools.sdpa_attn_compat as compat

compat.install()

if len(sys.argv) < 2:
    raise SystemExit(__doc__)

module, rest = sys.argv[1], sys.argv[2:]
sys.argv = [module, *rest]
runpy.run_module(module, run_name="__main__", alter_sys=True)
