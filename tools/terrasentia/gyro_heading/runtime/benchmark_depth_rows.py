"""Paired CPU timing of archived TrackedDepth.rows on the final TerraSentia edge list."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import tempfile
from time import perf_counter

import numpy as np
import torch
from temporal_depth import TrackedDepth


def prepare(snapshot):
    # Keep the real edge ordering, repeated pairs, image coordinates, masks and
    # sampled map values. The archive omits BA's pre-update poses and patches.
    # Use a controlled geometry to exercise the real code in every variant.
    with np.load(snapshot, allow_pickle=False) as data:
        frame_ids, inv = np.unique(np.r_[data["source_frame"], data["target_frame"]],
                                   return_inverse=True)
        src, dst = np.split(inv, 2)
        point_ids, point = np.unique(data["point_id"], return_inverse=True)
        xy = data["xy"]
        valid = data["depth_available"]
        maps = {}
        for i in np.unique(dst):
            rho = np.zeros((468, 832), np.float32)
            precision = np.zeros_like(rho)
            take = (dst == i) & valid
            x, y = np.rint(xy[take]).astype(int).T
            rho[y, x] = 1 / data["observed_z_m"][take]
            precision[y, x] = data["inverse_depth_precision"][take]
            maps[i] = (rho, precision)
        active = torch.from_numpy(data["visual_accepted"].astype(np.float32))
        birth = torch.from_numpy(data["birth_depth_available"].astype(np.float32))
        accepted = data["factor_accepted"]
    poses = torch.eye(4).repeat(1, len(frame_ids), 1, 1)
    patches = torch.zeros(1, len(point_ids), 3, 1, 1)
    first = np.unique(point, return_index=True)[1]
    patches[0, :, :2, 0, 0] = torch.from_numpy(xy[first])
    patches[0, :, 2, 0, 0] = 0.5
    camera = torch.tensor([342.52511597, 342.52511597, 407.89151001, 221.78985596])
    inputs = (poses, patches, camera.repeat(1, len(frame_ids), 1),
              torch.from_numpy(xy)[None], active.view(1, -1, 1, 1).expand(-1, -1, 2, -1),
              torch.from_numpy(src), torch.from_numpy(dst), torch.from_numpy(point))
    return maps, inputs, birth, accepted


def run_group(out, opts, prepared, check):
    maps, inputs, birth, accepted = prepared
    depth = TrackedDepth(maps.__getitem__, out=out, **opts)
    outputs = []
    start = perf_counter()
    for iteration in range(4):
        inputs[0][0, -1, 2, 3] = 0.01 * iteration
        rows = depth.rows(*inputs, frame=3597, birth_weights=birth)
        if check:
            np.testing.assert_array_equal(depth.latest["factor_accepted"], accepted)
            outputs.append(tuple(x.clone() for x in rows))
    if opts.get("final_snapshot"):
        depth.flush_snapshot()
    elapsed = (perf_counter() - start) * 1000
    digest = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in out.iterdir()}
    return elapsed, outputs, digest


def benchmark(snapshot, repeats):
    torch.set_num_threads(1)
    prepared = prepare(snapshot)
    modes = {"baseline": {}, "final": {"final_snapshot": True},
             "final_and_reuse": {"final_snapshot": True, "reuse_observations": True}}
    timings = {name: [] for name in modes}
    names = list(modes)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        # Unmeasured warmup doubles as tensor-wise and snapshot equivalence check.
        reference = None
        for name, options in modes.items():
            _, outputs, digest = run_group(root / name, options, prepared, True)
            if reference is None:
                reference = outputs, digest
            else:
                if reference[1] != digest:
                    raise ValueError(f"Final snapshot/summary mismatch in {name}")
                for group_a, group_b in zip(reference[0], outputs):
                    for a, b in zip(group_a, group_b):
                        torch.testing.assert_close(a, b, rtol=0, atol=0)
        for i in range(repeats):
            for name in names[i % len(names):] + names[:i % len(names)]:
                ms, _, digest = run_group(root / name, modes[name], prepared, False)
                if digest != reference[1]:
                    raise ValueError(f"Final snapshot/summary mismatch in {name}")
                timings[name].append(ms)
    return dict(snapshot_sha256=hashlib.sha256(snapshot.read_bytes()).hexdigest(),
                rows=len(prepared[-1]), accepted=int(prepared[-1].sum()),
                torch_version=str(torch.__version__), numpy_version=np.__version__,
                calls_per_sample=4, samples_per_mode=repeats, threads=1,
                median_ms={key: median(vals) for key, vals in timings.items()},
                samples_ms=timings)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    print(json.dumps(benchmark(args.snapshot, args.repeats), indent=2))
