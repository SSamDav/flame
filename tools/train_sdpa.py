"""Run flame training with the SDPA/NoPE shim installed, without editing flame/train.py.

    python -m tools.train_sdpa --job.config_file flame/models/fla.toml ...

Accepts exactly the arguments of `flame.train` (it delegates to the same JobConfig). Under
torchrun use `-m tools.train_sdpa` in place of `-m flame.train`. Everything else -- the
pins, `--training.data_backend tasklets`, the LR sweep -- is unchanged; see ENV-NOTES.md.
"""
from __future__ import annotations

import os

import tools.sdpa_attn_compat as compat

compat.install()

import torch  # noqa: E402

from flame import train as flame_train  # noqa: E402


def _main() -> None:
    flame_train.init_logger()
    config = flame_train.JobConfig()
    config.parse_args()
    try:
        flame_train.main(config)
    finally:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    _main()
