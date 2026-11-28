#!/usr/bin/env bash
# Shared inputs for every method's run.sh, from the extracted data package rec1-identity-gold-4min-v1.
#
#   data/prepare_inputs.sh <extracted package dir> <out dir> [ffmpeg]
#
# <out dir> must not exist; it is what the methods' run.sh call /workspace/data. ffmpeg needs libx264 (the comparison used
# the static build of imageio-ffmpeg 0.8.1, ffmpeg 9.0.2). Writes:
#   rec1_0000-0400_copy.mp4    the 8 chunks concatenated without re-encoding (original HEVC pixels), 7,200 frames
#   rec1_0000-0400.mp4         the same, re-encoded to H.264 CFR 30 fps, GOP 30, crf 14 (reliable seeking), 7,200 frames
#   frames_window.csv          frame_id, window_index (= decoded frame k), chunk_index, chunk_frame_index
#   v4_detections_window.csv   the package's detections.csv (v4 detector, frames 4052512-4059711)
#   old_tracks_window.csv      the package's reference boxes (not an input to any method)
#   inputs.sha256
# Decoded frame k of either video = frame_id 4052512 + k (checked in the comparison by re-running the detector).
set -euo pipefail
PKG=${1:?package dir}; OUT=${2:?out dir}; FF=${3:-ffmpeg}
[ -e "$OUT" ] && { echo "exists: $OUT" >&2; exit 1; }
H=$(ls -d "$PKG"/records/rec1/*/ | head -1)
mkdir -p "$OUT"
for f in $(ls "$H"video/raw_*.mp4 | sort); do echo "file '$f'"; done > "$OUT/rec1_0000-0400.list"
"$FF" -hide_banner -loglevel error -f concat -safe 0 -i "$OUT/rec1_0000-0400.list" -c copy "$OUT/rec1_0000-0400_copy.mp4"
"$FF" -hide_banner -loglevel error -f concat -safe 0 -i "$OUT/rec1_0000-0400.list" -map 0:v:0 -fps_mode cfr -r 30 \
  -c:v libx264 -preset veryfast -crf 14 -g 30 -pix_fmt yuv420p "$OUT/rec1_0000-0400.mp4"
awk -F, 'NR==1{print "frame_id,window_index,chunk_index,chunk_frame_index"; next} {print $1","$1-4052512","$4","$5}' "$H"frames.csv > "$OUT/frames_window.csv"
cp "$H"detections.csv "$OUT/v4_detections_window.csv"
cp "$PKG/segments/tracks_window.csv" "$OUT/old_tracks_window.csv"
(cd "$OUT" && shasum -a 256 *.mp4 *.csv > inputs.sha256 2>/dev/null || sha256sum *.mp4 *.csv > inputs.sha256)
cat "$OUT/inputs.sha256"
