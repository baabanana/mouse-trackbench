# Comparison with published multi-animal tracking methods (methods text)

Draft for the paper's comparison section. Citation keys refer to `docs/references.bib` (every entry checked against the
publisher, proceedings or arXiv page; see `docs/references.md`). All numbers come from `results/final_table.csv`.

## Method selection

We looked for methods that (i) were published in a major journal or conference, (ii) explicitly claim to keep individual
identities over long periods, for multiple animals or for generic multi-object tracking, (iii) release code and weights that
run offline on a Linux GPU server, and (iv) could plausibly handle our setting: a top-down camera, 19 visually identical black
mice, an arena with a maze, a feeding area, nests and tubes, and frequent overlap between animals.

Six methods were selected: idtracker.ai, version 6 [idtrackerai2026; first version idtrackerai2019]; TRex [trex2021];
SLEAP [sleap2022]; multi-animal DeepLabCut, version 3 [madlc2022]; SAM 2.1 [sam2_2025]; and SAM 3.1 [sam3_2026]. As
generic multi-object trackers we used ByteTrack [bytetrack2022], OC-SORT [ocsort2023] and BoT-SORT [botsort2022; a preprint],
all through BoxMOT 26.0.0 [boxmot]. We excluded Live Mouse Tracker [lmt2019], which requires a depth camera and RFID hardware
that our setup does not have; vmTracking [vmtracking2025], which requires re-annotating videos with per-animal virtual
markers; ADPT [adpt2025], whose identification needs separate training videos of every individual; SAM2MOT [sam2mot2026],
whose code was not released; and SAMURAI [samurai2024] and DAM4SAM [dam4sam2025], which track single objects. The pretrained
SuperAnimal-TopViewMouse model [superanimal2024] predicts poses frame by frame without identities and was therefore not run
on its own.

## Experimental setup

All methods were run on the same 4-minute recording: 7,200 frames at 30 fps, 1024×1024 pixels, from the top-down infrared
camera of a large arena with 19 RFID-tagged black mice (the released data package rec1-identity-gold-4min-v1). No method
received the RFID reads, except our own system.

The runs form three groups. (1) Published methods with their own detection or segmentation: idtracker.ai (M01), TRex (M02),
SLEAP (M03), DeepLabCut (M04, and M04b with its transformer re-identification), SAM 2.1 (M05) and SAM 3.1 (M06). SAM 2.1
needs prompts: it received the boxes of our detector on the first frame only (16 boxes; three mice were not visible) and no
prompts afterwards. (2) Trackers on our detections: the tracking and identification stages of TRex (X02) and SLEAP (X03),
and ByteTrack, BoT-SORT and OC-SORT (G01–G03), all fed the same boxes from our v4 detector (score ≥ 0.35; SLEAP also
received its 8 keypoints). This separates the effect of detection from that of tracking. (3) Our system (B02: v4 detector,
v4 tracker and RFID identity layer) and the same tracker with the RFID identities removed (B03).

SLEAP and DeepLabCut were trained on our 8-keypoint top-view pose dataset (1,237 training and 142 validation images; the
same data our detector was trained on), each with a wall-clock cap of 60 minutes on one RTX 3090 GPU (SLEAP: the
configuration from `sleap-nn config --auto`, top-down, 46.5 minutes; DeepLabCut: the default multi-animal ResNet-50 with
part-affinity fields, 80 instead of 200 epochs with the learning-rate schedule scaled, 54.5 minutes). idtracker.ai and TRex
train their identification networks on the video itself, as intended. All other parameters were left at their defaults,
except scene parameters (number of animals 19, the arena region, and for the threshold-based methods the intensity and area
ranges, chosen by inspecting 10 frames without access to the gold standard) and changes needed to run a method; every
non-default parameter, the environment, weights, compute, and any patch are listed per run in `methods/<ID>/`.

Each run's output was converted to boxes with persistent track identities: a method's own boxes, the bounding box of a mask
(largest connected component), the bounding box of the visible keypoints (at least 20 pixels per side), or, for centroids
during crossings in idtracker.ai, a fixed 45×37-pixel box (the median size of our detector's boxes).

## Ground truth, metrics and identity assignment

The gold standard (released with the data) has two parts. First, 304 questions built where a previous tracker had contacts
or track gaps: each contact is cut into 5-second slices and a person marks, for every mouse box at the start of a slice
(a "letter"), which box it is at the end; 296 questions were confirmed and 8 marked wrong and not corrected were excluded,
leaving 612 contact letters. Second, a per-frame gold trajectory: the confirmed answers link track segments into chains,
and RFID anchors (reads while a mouse is on a reader) name each chain, giving 42,654 box-frames of 17 mice outside contacts.

Every run is scored by the same code. Its boxes are matched per frame to the reference boxes at IoU ≥ 0.3; a question item
is assigned to the run's track that holds at least half of its frames, and items without such a track count as errors.

- **Frame-level identity accuracy** (main measure): the share of the 42,654 gold box-frames for which the run gives the
  correct identity; frames without a matched box count as errors. Our system reports RFID identities directly. Methods that
  report anonymous track numbers need a rule that names them; we use three. *first_seen* (main): each mouse is named once,
  by one-to-one assignment (Hungarian algorithm on overlap counts) within the 10 seconds after it first appears in the gold
  trajectory, and the names are never changed afterwards; tracks born later stay unnamed. This mirrors identifying each
  animal once and relying on the tracker afterwards. *posthoc* (upper bound): the optimal one-to-one assignment of tracks to
  mice over the whole 4 minutes, which uses the gold standard to name tracks. *start_subset* (robustness check): names from
  the first 10 seconds of the video only, scored on the 10 mice visible then. We also report first_seen accuracy over the last
  30 seconds.
- **Continuity through contacts**: the share of the 612 contact letters whose track number reaches the confirmed end box,
  and the shares of swaps (the number reaches another mouse), fragmentations (the track ends) and false continuations (the
  mouse has left but the number continues on a box).
- **Coverage**: the share of reference boxes matched by the run's boxes (IoU ≥ 0.3), and the boxes per frame.

## Confidence intervals

Frame-level accuracies are correlated within seconds, so their 95 % intervals come from a block bootstrap: the 4 minutes
are cut into 24 blocks of 10 seconds, blocks are resampled with replacement 2,000 times (seed 0), and the 2.5th and 97.5th
percentiles of the accuracy are reported. Contact-letter proportions carry exact Clopper–Pearson intervals; letters of the
same slice are not independent, so these intervals are too narrow.

## Limitations of this comparison

- TRex's visual identification, the step that provides long-term identities, stopped with an error in TRex itself at the
  end of its first training epoch, in M02 (900-frame test and full run) and in X02 (full run): TRex one-hot encodes the
  validation labels only over the identities that occur in the validation set (17 of 19 in M02, 18 in X02), while the
  network outputs 19, and the shapes do not broadcast. M02 and X02 are therefore TRex's tracking without visual
  identification. We did not patch TRex.
- SAM 3.1 was not run to completion: with default settings, a 900-frame session ran out of GPU memory after its first
  16 frames (18.95 GiB allocated plus 1.27 GiB requested, with 20.1 GiB of the 24 GB card free); it produced no result.
- DeepLabCut's tracklet stitching produced 14 tracks for 19 animals (at most 14 boxes per frame); we did not tune it.
- idtracker.ai and TRex segment animals by thresholding; on our floor this cannot separate black mice that touch, giving
  about 13 objects per frame against 16.4 boxes from our detector.
- Boxes that do not match a reference box count as errors. This penalises methods whose boxes differ in shape (whole-pile
  blobs, keypoint extents); replacing all of idtracker.ai's boxes with fixed boxes changed its accuracy by less than one
  percentage point (34.5 % to 33.8 %).
- The data cover 4 minutes of one recording, and the questions were placed where a previous tracker had events.

## Software and data availability

Code: the mouse-trackbench repository (one directory per run with its entry script, parameters, environment and patches;
`scripts/reproduce.sh` rescoring every run from the two data packages). Data: rec1-identity-gold-4min-v1 (video, detector and
tracker outputs, RFID reads, gold standard, scorer; CC BY 4.0) and trackbench-results-v1 (every run's output and scores;
CC BY 4.0).
