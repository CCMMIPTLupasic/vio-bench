"""Feed recorded frontend observations through actual CPU stream and publisher."""

import numpy as np
from tools.native_joint.streaming import PoseStream, StreamTuning
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.run_online import stream_tuning
from tools.native_joint.horizon_scale import HorizonScale
from tools.native_joint.motion_bias import fit_bias


def replay(a, profile):
    tuning = StreamTuning(**stream_tuning(profile))
    stream = PoseStream(
        a["T"], a["K"], a["stamps"], a["rates"], a["acc"], tuning=tuning
    )
    anchor = Anchor()
    if tuning.propagate_scale:
        anchor.scale = HorizonScale()
    updates = {}
    for end, n in a["edges"][tuning.bias_warmup - 1 :: 10]:
        if n >= 10:
            block = a["pairs"][:n]
            updates[a["native"][end, 0]] = fit_bias(block[:, 0], block[:, 1:])
    stream.course._observe = lambda native, image: updates.get(native[0])
    output = []
    settled = []
    diagnostic = []
    k = 0
    for at, head in zip(a["at"], a["head"]):
        while k < len(a["native"]) and a["native"][k, 0] <= at:
            result = stream.push(
                a["native"][k],
                a["projected"][k],
                None,
                lambda: a["obs"][k - 2].astype(float),
            )
            if result:
                anchor.update(a["native"][k], result[-1])
                settled.extend(result)
                if stream.gyro_tilt is not None:
                    model = stream.gyro_tilt
                    diagnostic.append([anchor.time, model.tau, *model.delta])
            k += 1
        if np.isfinite(at):
            assert anchor.time == at
        output.append(anchor.apply(head[None])[0])
    return np.array(output), np.array(settled), np.array(diagnostic)
