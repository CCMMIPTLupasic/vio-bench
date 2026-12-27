"""Different ROVER locations as a control with the same camera calibration."""

import json
from pathlib import Path

import cv2
from tools.route_map.seasons import run

if __name__ == "__main__":
    cv2.setNumThreads(1)
    results = {
        name: run(name, q) for name, q in [("garden", "park"), ("park", "garden")]
    }
    print(results)
    Path("negative.json").write_text(json.dumps(results, indent=2))
