#!/usr/bin/env python3
"""`sleap-nn train` with a wall-clock cap on the training loop (M03: 60 min for all stages together).

sleap-nn 0.3.5 has no time-limit option, and stopping it with Ctrl-C / SIGINT is unsafe: its trainer
catches KeyboardInterrupt and then DELETES the whole run folder (model_trainer.py, "Training canceled -
cleaning up run folder").  So instead this wrapper passes Lightning's own `max_time` to the
lightning.Trainer that sleap-nn builds (single-GPU path, same process).  Lightning's Timer callback
stops training gracefully at the cap; the ModelCheckpoint callback has already kept best.ckpt (lowest
val loss) and sleap-nn then runs its normal post-training evaluation.  Nothing else is changed.

usage: SLEAP_TRAIN_MAX_MIN=30 python train_capped.py <config.yaml> [hydra overrides...]
"""
import os
import sys
import time

cap_min = float(os.environ["SLEAP_TRAIN_MAX_MIN"])

import lightning as L  # noqa: E402

_orig_init = L.Trainer.__init__


def _init(self, *args, **kwargs):
    kwargs["max_time"] = {"minutes": cap_min}
    print(f"[train_capped] {time.strftime('%Y-%m-%dT%H:%M:%S')} lightning.Trainer(max_time={cap_min} min)",
          flush=True)
    _orig_init(self, *args, **kwargs)


L.Trainer.__init__ = _init

from sleap_nn.cli import cli  # noqa: E402

sys.argv = ["sleap-nn", "train"] + sys.argv[1:]
cli()
