#!/usr/bin/env bash
# Fetch boxmot's default BoT-SORT ReID weights (osnet_x0_25_msmt17.pt, 3.06 MB) and verify the sha256.
# Used only by G02.  Run INSIDE the container `trackbench` (or any machine that has the env):
#   bash setup.sh [DEST]
#     DEST  default /workspace/methods/mot_baselines/weights/osnet_x0_25_msmt17.pt
#           (the path used by the archived G02 run)
#   env PY              python of the env that has boxmot 26.0.0 (default /workspace/envs/common3/bin/python)
#   env EXPECTED_SHA256 default 6f57607f...f59f99 (also in methods/G02/weights.sha256)
#
# Nothing is installed.  The weights are downloaded from the Google Drive URL that is hard-coded in
# boxmot (boxmot.reid.core.catalog.TRAINED_URLS) and saved next to the code, NOT into site-packages/models
# of the shared env.  An existing file is never overwritten, only checked.
set -euo pipefail
PY=${PY:-/workspace/envs/common3/bin/python}
W=${1:-/workspace/methods/mot_baselines/weights/osnet_x0_25_msmt17.pt}
EXPECTED=${EXPECTED_SHA256:-6f57607fed9f502b9efed546108132ee715df5a5b6e6932c6269bacb47f59f99}
mkdir -p "$(dirname "$W")"

"$PY" -I - <<'PYEOF'
import boxmot, torch, cv2, numpy, pandas
print("boxmot", boxmot.__version__, "| torch", torch.__version__, "| cv2", cv2.__version__,
      "| numpy", numpy.__version__, "| pandas", pandas.__version__)
PYEOF

if [ -e "$W" ]; then
  echo "weights already present: $W"
else
  "$PY" -I - "$W" <<'PYEOF'
import sys
from pathlib import Path
from boxmot.reid.core.catalog import TRAINED_URLS
from boxmot.resources.download import download_file
dest = Path(sys.argv[1])
download_file(TRAINED_URLS["osnet_x0_25_msmt17.pt"], dest)
PYEOF
fi
GOT=$(sha256sum "$W" | cut -d' ' -f1)
echo "$GOT  $W"
[ "$GOT" = "$EXPECTED" ] || { echo "sha256 mismatch: expected $EXPECTED" >&2; exit 5; }
echo "sha256 OK"
