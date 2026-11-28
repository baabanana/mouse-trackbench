# Tracker settings shared by M03 (run_m03.sh) and X03 (run_x03.sh) -- sourced, never edited per run.
# sleap-nn 0.3.5 docs, Tracking guide, "Example Configurations -> Crowded Scenes":
#   -t --candidates_method local_queues --tracking_window_size 10 --max_tracks 10
# with max_tracks = 19 (our known number of mice).  Everything else is the default classic tracker:
# --tracker classic, --features keypoints, --scoring_method oks (oks_stddev 0.025), --scoring_reduction mean,
# --track_matching_method hungarian, no flow / Kalman, no --link_tracklets, no culling.
TRACK_FLAGS=(--tracking --candidates_method local_queues --tracking_window_size 10 --max_tracks 19)
