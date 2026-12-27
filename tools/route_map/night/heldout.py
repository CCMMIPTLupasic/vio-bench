"""Last three public drives. Freeze the hypothesis before obtaining data."""

import sys
import time

import cv2
from tools.route_map.night.compare_v2 import compare_all
from tools.route_map.night.validation import P, collect

HELD = ["2023-12-22-14-29-43", "2023-12-26-13-39-43", "2023-12-26-15-48-38"]
if __name__ == "__main__":
    cv2.setNumThreads(1)
    for n in HELD:
        if time.time() > int(sys.argv[1]):
            break
        try:
            collect(n, int(sys.argv[1]))
            if (P / n / "v2obs.npz").exists():
                compare_all(P / n)
        except Exception:
            import traceback

            traceback.print_exc()
