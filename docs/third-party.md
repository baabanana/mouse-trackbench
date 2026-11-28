# Third-party software, licenses and outbound network use

## What this repository contains

- Our own code only: the per-run entry scripts and converters in `methods/`, the scorer in `eval/`, the release and
  reproduction scripts in `scripts/` and `data/`. **No third-party source code is copied into the repository** (checked per
  run directory; `methods/M05/run.py` re-implements a few lines of SAM 2's frame normalisation instead of copying them).
- `scripts/verify_release.py` and `scripts/check_privacy.py` come from our own mouse-identity-gold repository (MIT,
  https://github.com/baabanana/mouse-identity-gold).
- The data package bundles mouse-identity-gold's `idgold/` package (MIT, commit `cfe35ef` plus a one-line fix) with its
  LICENSE file. Commit ids of mouse-identity-gold in this repository refer to its internal history; the public repository
  starts from a single snapshot of its main branch at `90f8520` (2026-11-27), which already contains that fix.

## License of this repository

**AGPL-3.0-only** (file `LICENSE`). Reasons: our scripts import and are distributed for use with boxmot (AGPL-3.0)
and idtracker.ai (GPL-3.0-or-later), and drive TRex (AGPL-3.0-or-later) and sleap-nn (GPL-3.0); AGPL-3.0 is compatible with
GPL-3.0 (section 13) and matches mouse-pose8, which is AGPL-3.0 because of ultralytics. A permissive license (MIT, like
mouse-identity-gold) would be possible for the scorer alone (`eval/`, which needs only numpy, pandas, scipy and the MIT idgold
package), but not for the method wrappers that import GPL/AGPL code.

## The tracking methods (installed by each run's setup, not redistributed)

| Run | Software | License | Weights / models |
|---|---|---|---|
| G01–G03 | boxmot 26.0.0 | AGPL-3.0 | G02: OSNet x0.25 ReID weights downloaded by boxmot from a Google Drive URL; their license was not checked |
| M01 | idtracker.ai 6.0.14 | GPL-3.0-or-later | none (trained on the video) |
| M02, X02 | TRex 2.0.1 | AGPL-3.0-or-later (part of its source GPL-3.0) | none (visual identification trains on the video) |
| M03, X03 | sleap-nn 0.3.5, sleap-io | GPL-3.0 (sleap-nn), BSD-3-Clause (sleap-io) | M03 trained on our pose dataset (CC BY 4.0, mouse-pose8) |
| M04, M04b | DeepLabCut 3.0.2 | LGPL-3.0 | trained on our pose dataset; ImageNet-pretrained ResNet-50 from torchvision |
| M05 | SAM 2 (commit 2b90b9f) | Apache-2.0 | sam2.1_hiera_large (Apache-2.0) |
| M06 | SAM 3 (commit 31cb7e62) | SAM License (Meta, 2025-11; not an OSI license) | sam3.1 checkpoint, same license |
| all | PyTorch, numpy, pandas, scipy, OpenCV | BSD / BSD / BSD / BSD / Apache-2.0 | |

## Outbound network use and how it is switched off

| Tool | What it sends | Switch |
|---|---|---|
| idtracker.ai | a usage report (date, time zone, platform, versions, the full command line including paths) to its developers' analytics server; a version check on PyPI | `IDTRACKERAI_DISABLE_ANALYTICS=1` (set in `methods/M01/run.sh`); the PyPI version check has no switch |
| ultralytics (not used by any run here; used by the v4 detector) | anonymous usage events to Google Analytics when `sync` is on (default) | `YOLO_OFFLINE=1`, or `yolo settings sync=False` |
| huggingface_hub / hf_xet (downloads) | download telemetry, including a download summary to the Xet storage service | `HF_HUB_DISABLE_TELEMETRY=1`; `HF_HUB_OFFLINE=1` once weights are local |
| TRex | an update check, off by default | `app_check_for_updates=manually` (set in the TRex runs) |
| boxmot, sleap-nn, sleap-io, DeepLabCut, SAM 2, SAM 3 | none found besides downloads | the run scripts set `YOLO_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1` anyway |

During the original runs, before these switches were set, idtracker.ai sent one usage report (from its 900-frame test),
the alignment check's two ultralytics predictions would have sent anonymous usage events, and DeepLabCut's weight download
sent one Xet download summary. None of them contained video, annotations or results.
