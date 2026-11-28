# Runs

One directory per run of the comparison. Each is self-contained: `README.md` (what was run, every non-default parameter and
why, environment, weights, compute and time, patches and failures, outputs, provenance), `run.sh` (the single entry point,
from the shared inputs in `data/` to `result.csv`), `config.json`, `env.txt`. Code shared by the runs of one tool is in
`_shared/<tool>/`. Numbers: `results/final_table.csv` only.

| ID | Run | Group | Status | Reproduction check of `run.sh` (paper-prep, 2026-11-27) |
|---|---|---|---|---|
| G01 | ByteTrack (boxmot 26.0.0) on v4 boxes | generic tracker on v4 boxes | pass | full rerun: result.csv byte-identical |
| G02 | BoT-SORT (boxmot 26.0.0, default ReID) on v4 boxes | generic tracker on v4 boxes | pass | 900 frames: byte-identical to the archived run's first 900 frames |
| G03 | OC-SORT (boxmot 26.0.0) on v4 boxes | generic tracker on v4 boxes | pass | full rerun: byte-identical |
| X02 | TRex 2.0.1 tracking on v4 boxes | published tracker on v4 boxes | partial (visual identification crashed) | full rerun: precomputed input and result.csv byte-identical |
| X03 | SLEAP (sleap-nn 0.3.5) tracker, track-only, on v4 boxes + keypoints | published tracker on v4 boxes | pass | 900 frames: byte-identical to the archived smoke |
| M01 | idtracker.ai 6.0.14 | published, own segmentation | pass | 900 frames: same segmentation; identities differ (idtracker.ai sets no seed) |
| M02 | TRex 2.0.1 official pipeline | published, own segmentation | partial (visual identification crashed) | not rerun (same TRex scripts as X02) |
| M03 | SLEAP trained on our pose data (top-down) | published, own detection | pass | 900 frames with the trained models: byte-identical (training not rerun) |
| M04 | DeepLabCut 3.0.2 multi-animal, trained on our pose data | published, own detection | pass | 900 frames with the trained snapshot: byte-identical; full outputs re-converted: identical (training not rerun) |
| M04b | M04 + transformer re-ID | published, own detection | pass | archived outputs re-converted: identical (not rerun: it writes a 14.7 GB feature file) |
| M05 | SAM 2.1 hiera_large, v4 boxes as frame-0 prompts | published, own masks | pass | 900 frames: masks and result.csv bit-identical |
| M06 | SAM 3.1, text prompt "mouse" | published, own detection | not run (GPU memory) | not run (would run out of memory again) |

B02 (our system with RFID identity) and B03 (its tracker without RFID) are outputs of our own system, whose code is not
part of this repository; their result files are in the results package.

Training data note: M03 and M04 were trained on the full internal version of the 8-keypoint pose dataset (1,237 training
and 142 validation images). The public mouse-pose8 dataset v4 contains 891 of the 1,517 images (it leaves out the 626 images
of the `legacy2025` subset); retraining on the public part gives different models.

## References to `experiments/`, `LOG.md` and `docs/0002`

The READMEs cite their evidence: `experiments/<ID>_*/...` and `experiments/LOG.md` are the comparison's working archive
(run logs, server paths, intermediate files). It is **not part of this repository**; every fact the READMEs rely on is
stated in the README itself, and the outputs and scores are in the results package. `docs/0002-candidates-research.md` (the
survey used to select the methods, in Chinese) is included. Server-specific names are replaced: `<workdir>` is the
comparison's work directory (mounted as `/workspace` in the container), `gpu-server` the machine with the two RTX 3090,
`<user>` the account.
