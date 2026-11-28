# Release check (2026-11-27; public code snapshot 2026-11-29)

State (2026-11-29): **the code is public**, at https://github.com/baabanana/mouse-trackbench, as a new history with one commit
made from the checked tree. **The data and results packages are not public**; they are available on request (contact the
authors via the poster page, https://neuroalliance26.murinova.com). The checks of the next two sections were run on
2026-11-27 with the packages; the last section lists what changed for the public snapshot and what was checked on it.

## What was checked, and the results

| Check | Command | Result |
|---|---|---|
| Tests | `scripts/test.sh` | pytest 3 passed; all `*.sh` parse; all `*.py` compile; all `*.json` parse; privacy check 133 files, 0 findings |
| Data package integrity | `python3 verify_release.py rec1-identity-gold-4min-v1 --extract-to <dir>` | ok (54 files) |
| Results package integrity | `python3 verify_release.py trackbench-results-v1 --extract-to <dir>` | ok (308 files) |
| Packages are deterministic | build each package twice from the same inputs, `cmp` the tars | byte-identical (data tar sha256 `d3f3780e…`, results tar `a77d3b7e…`) |
| Reproduce every number from the packages | `scripts/reproduce.sh --data <data pkg> --results <results pkg>` | exit 0 in 1 min 48 s: 13 runs rescored, 104 score files compared with the results package, 0 differences; final table 420 cells identical to the package's and to `results/final_table.csv` |
| Public scorer = internal scorer | results package build compares its final table with the internal one | 420 cells identical (mapping the card ids to T01–T20 changed no tie) |
| Data package content | compare with the sources | detections, visual tracks, frame table byte-identical; videos byte-identical to the original chunks; tracks identical except the mapped `mouse_id` / `mouse` columns; gold 42,654 rows, 17 mice; idgold metrics on the package equal those of the internal kit |
| Inputs from the package | `data/prepare_inputs.sh` on macOS (Homebrew ffmpeg 9.0.2) | copy-concatenated video: 7,200 frames, decoded frames identical to the comparison's input (`framemd5`); re-encoded video decodes to different pixels with this x264 build (see `data/README.md`) |
| Method entry points | each `methods/<ID>/run.sh` on the GPU server (paper-prep) | see `methods/README.md`: G01, G03, X02 full reruns and G02, X03, M03, M04, M05 900-frame reruns byte-identical to the archived outputs; M01 same segmentation, identities differ (no seed); M06 not run |

## Privacy scan

Scanned: the repository's tracked files, both packages (extracted and as packaged), the public figure data. Tools: the
project's private name lists (internal hosts, servers, devices, accounts, paths, dataset names; record and batch ids, real
card numbers), an image-metadata scan, and `scripts/check_privacy.py` (private IPs, personal paths, e-mail, keys).

| Target | Hits | What they are |
|---|---|---|
| repository (133 files) | 40 (first list) + 0 (second list) | all inside third-party package lists (`methods/*/env.txt`) and one README: CUDA package versions that look like `10.x.x.x` addresses, conda-forge build paths `/home/conda/feedstock_root/...`, TRex's install path `usr/share/trex/`, the conda package of the Source Code Pro font (version 2.038). No internal name. |
| data package, 8 videos | inside the compressed bitstream only | every match is in the `mdat` box (HEVC data: random byte sequences that happen to equal short entries); the only metadata strings are `Lavc62.11.100 hevc_nvenc`, `Lavf62.3.100`, `VideoHandler`, `mdirappl` |
| data package, `tracks.csv` | 31 | digit runs inside keypoint-score decimals (`0.xxxx`); no card number occurs as a field value |
| results package | 2 | digit runs inside two IoU decimals of `scored/X03/*/box_match.csv`; not a field value |
| public figure data (15 files) | 0 | |
| images | none in the repository or the packages | |

One real finding during the check, fixed before the commit: `data/align_check.py` had an internal model path as the
default of `--model` (now `/workspace/data/X1.pt`). The copy script that removes internal names from the method directories
now stops on any remaining internal system name instead of copying it.

Public names: the record is `rec1`, its site `siteE`; RFID cards are T01–T20 (U01… would be cards not on the roster; none
occur); readers are given by row and column only; printed card numbers are blanked; record, device and batch ids, host
names, internal addresses, personal paths and storage paths do not occur. The git author is a placeholder.

## Not part of this repository

- Our own system (the detector training, the tracker, the RFID identity layer and its rules): only its outputs (B02, B03)
  are in the results package.
- The comparison's working archive (`experiments/`: logs, server paths): the run READMEs restate what they rely on.
- The trained M03 (SLEAP) and M04 (DeepLabCut) models: trained on the internal pose dataset, which includes 626 images of
  unclear origin that are not released.

## Public code snapshot (2026-11-29)

Made with `git archive` from the checked tree (internal commit `d71561d`); the history starts again with one commit. What
changed (text only, no code, no file added or removed):

- author and affiliation (`CITATION.cff`, both READMEs) and `repository-code` in `CITATION.cff`;
- the license decision, AGPL-3.0-only (`docs/third-party.md`, both READMEs; the reasons are unchanged);
- data availability: the packages are not public and are available on request; behaviour data are open through a demo MCP
  server (both READMEs, `docs/datacards/`, `CITATION.cff`). The data cards inside the 2026-11-27 packages still carry the
  earlier wording (author placeholder, "not published");
- a note in `docs/third-party.md` and the data card that mouse-identity-gold commit ids refer to its internal history;
- this file.

| Check, on the committed tree | Result |
|---|---|
| `scripts/test.sh` | pytest 3 passed; all `*.sh` parse, all `*.py` compile, all `*.json` parse; privacy check 133 files, 0 findings |
| the private name lists and generic secret patterns | no hit outside the intended author line, affiliation and published URLs, except the 40 false positives of the privacy table above (package versions, conda-forge build paths, TRex's install path, the font package) |
| image metadata | no image files |
| data files | none. The one CSV is `results/final_table.csv` (14 rows × 30 columns of summary numbers, no per-frame data); the `*.json` files are run configurations and four M05 equivalence summaries of about 300 bytes; the `*.txt` files are package lists |
| files > 5 MB | none (largest: `LICENSE`, 34 KB) |
| absolute paths | container paths only (`/workspace/...`, `/opt/conda/...`, the container's `/tmp`, `/etc/passwd` in TRex's user-name workaround), `#!/usr/bin/env`, `/dev/null`, `/dev/stderr`, `/proc/self/status`, and conda-forge's build paths inside package lists; no path of the machines that were used |
| host names and private addresses | none; the only `10.x.x.x` strings are package versions (`nvidia-curand-cu12`) |
