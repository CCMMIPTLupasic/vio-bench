from pathlib import Path
import os, sys, csv, cv2
from time import perf_counter
import numpy as np
from tools.native_joint import streaming, run_online, motion_bias, joint_packet
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
from ape_metric import score, independent

cv2.setNumThreads(1)


def publish(a, y):
    anchor = Anchor()
    anchor.scale = HorizonScale()
    out = []
    k = 0
    for at, head in zip(a["at"], a["head"]):
        while k < len(y) and y[k, 0] <= at:
            anchor.update(a["native"][k], y[k])
            k += 2
        assert anchor.time == at
        out.append(anchor.apply(head[None])[0])
    return np.array(out)
