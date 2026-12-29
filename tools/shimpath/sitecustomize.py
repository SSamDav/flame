"""Install the SDPA/NoPE shim before any training code imports fla.

`train.sh` -- the paper's own launcher -- hard-codes `-m flame.train`, so an entry-point
swap is not available without editing it, and editing it would break the "same as the
paper" promise. Python imports `sitecustomize` at interpreter start-up, before torchrun's
module is imported, so putting this directory first on `PYTHONPATH` installs the shim for
whatever entry point runs. That is also what makes `transformer` and `samba` -- the two
baseline families with a full-attention layer -- able to build at all.

Harmless for the linear families: `install()` only rebinds symbols nothing calls there.
"""
import os
import sys

_repo = os.getcwd()
if _repo not in sys.path:
    sys.path.insert(0, _repo)

try:
    import tools.sdpa_attn_compat as compat

    compat.install()
except Exception:  # never stop a run from starting because the shim could not load
    pass
