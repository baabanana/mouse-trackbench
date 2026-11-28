#!/usr/bin/env python3
"""Pick the segment length for the full 7200-frame run from the 900-frame smoke log (memory growth).

Reads run.py progress lines "seg 0 N/900 frames ... gpu_alloc=AG gpu_peak=PG ... rss=RG", fits a line to
gpu_alloc and rss vs N over N>=300, and predicts for L in (7200, 3600, 2400, 1800, 1200, 900):
  gpu_peak(L) = alloc(900) + slope_gpu*(L-900) + (peak(900)-alloc(900))      must be <= 11 GiB
  rss(L)      = rss(900)   + slope_rss*(L-900)                                must be <= 90 GiB
Largest L that fits wins; overlap 0 if L=7200 else 30.  Prints "L O" on the last line.
"""
import re, sys
import numpy as np
pat = re.compile(r"seg 0 (\d+)/\d+ frames .*gpu_alloc=([\d.]+)G gpu_peak=([\d.]+)G .*rss=([\d.]+)G")
pts = [tuple(float(x) for x in m.groups()) for m in map(pat.search, open(sys.argv[1])) if m]
pts = np.array(pts)
use = pts[pts[:, 0] >= 300]
sg = np.polyfit(use[:, 0], use[:, 1], 1)[0]; sr = np.polyfit(use[:, 0], use[:, 3], 1)[0]
n, a, p, r = pts[-1]
print(f"smoke at N={n:.0f}: alloc {a}G peak {p}G rss {r}G; slope gpu {sg*1000:.2f} GiB/1000fr, rss {sr*1000:.2f} GiB/1000fr")
choice = None
for L in (7200, 3600, 2400, 1800, 1200, 900):
    g = a + sg * (L - n) + (p - a); m = r + sr * (L - n)
    print(f"  L={L}: predicted gpu_peak {g:.1f} GiB, rss {m:.1f} GiB")
    if choice is None and g <= 11 and m <= 90:
        choice = L
choice = choice or 900
print(choice, 0 if choice == 7200 else 30)
