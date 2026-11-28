# Inputs shared by all runs

The methods' `run.sh` scripts (in `methods/<ID>/`) were run inside a container whose `/workspace` is the work directory of
the comparison; the shared inputs are in `/workspace/data/`. Make them from the data package:

```bash
python3 <data package>/verify_release.py <data package> --extract-to <dir>
data/prepare_inputs.sh <dir>/rec1-identity-gold-4min-v1 <work>/data [ffmpeg with libx264]
```

| file | what | sha256 of the file the comparison used |
|---|---|---|
| `rec1_0000-0400_copy.mp4` | 8 chunks concatenated with `-c copy` (original HEVC pixels), 7,200 frames | `c4d02527b9a0debd…` |
| `rec1_0000-0400.mp4` | the same chunks re-encoded: H.264, constant 30 fps, `-crf 14 -g 30 -preset veryfast -pix_fmt yuv420p`, 7,200 frames | `ba6e4f754c86ccb9…` |
| `frames_window.csv` | frame_id, window_index (= decoded frame k), chunk_index, chunk_frame_index | (the comparison's copy also covered 4:00–10:00) |
| `v4_detections_window.csv` | v4 detector boxes and 8 keypoints, score ≥ 0.35 | (the comparison's copy also covered 4:00–10:00; methods read 0:00–4:00 only) |
| `old_tracks_window.csv` | reference boxes (not an input to any method) | |

- Frame mapping: decoded frame k of either video = frame_id 4052512 + k; coordinates are the original 1024×1024 pixels.
  The comparison checked this by re-running the v4 detector on decoded frames: on the copy-concatenated video it reproduced
  the stored detections exactly (median centre distance 0.0 px at offset 0 on 55 of 55 sampled frames); on the re-encoded
  video 0.13 px.
- The comparison made the videos with imageio-ffmpeg 0.8.1 (ffmpeg 9.0.2, static Linux build). Checked 2026-11-27 with
  `prepare_inputs.sh` on macOS (Homebrew ffmpeg 9.0.2): `rec1_0000-0400_copy.mp4` has different file bytes but **identical
  decoded frames** (the `framemd5` of all 7,200 frames equal those of the comparison's file); the re-encoded
  `rec1_0000-0400.mp4` decodes to **different** pixels (another x264 build). For runs that read the re-encoded video
  (M01–M06), use the same static ffmpeg build to get the comparison's exact input; with another build, expect small
  differences in their outputs. G01–G03, X02 and X03 read only the detections and are unaffected.
- Our scores do not depend on these files: `scripts/reproduce.sh` rescores the stored outputs (results package).

Other files here:

- `make_common_env.sh`: builds the shared tools environment `envs/common3` (torch 2.6.0+cu124, boxmot, ultralytics,
  OpenCV headless, pandas, scipy) used by G01–G03 and by several converters.
- `align_check.py`: the frame-alignment check described above (re-runs the v4 detector on sampled decoded frames and finds
  the best frame offset; needs the mouse-pose8 `pose8v4-x.pt` weights).
- `extract_frames.py`: writes chosen decoded frames as JPEG (used for visual checks).
- The comparison made its inputs on the server from the original record with two internal scripts (`prepare_inputs.sh`,
  `prepare_inputs_v2.sh`, which read the record's storage paths); `prepare_inputs.sh` here does the same from the data package.
