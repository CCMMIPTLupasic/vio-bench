"""Replay one prepared sequence from a frozen VIO Bench run plan on CPU.

Run as python -m tools.native_joint.run_landmarks. Ground truth is evaluated
separately. The plan names the frontend cache, registered depth and IMU file.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from scipy.spatial.transform import Rotation
from .short_window import Pair, solve_block, conditional_bias_covariance
from .motion_groups import fit_groups
from . import landmark_block
from .native_translation import NativeTranslation


def cached_packets(cache, frames):
    """Validate the declared LEAP prediction cadence over the requested prefix."""
    manifest = json.loads((cache / "manifest.json").read_text())
    cadence = int(manifest["kf_stride"])
    if frames < 2 or cadence < 1:
        raise ValueError(
            "A positive tracker cadence and at least two input frames are required"
        )
    expected = range(1, frames + 1, cadence)
    packets = []
    for fid in expected:
        path = cache / f"frame_{fid:06d}.npz"
        if not path.is_file():
            raise ValueError(
                f"Missing tracker packet {fid} of {expected[-1]} in {cache}"
            )
        packets.append(path)
    return packets, expected[-1] - 1


def depth_reader(seq, frames, pool=None):
    """Keep ordered frame requests, allowing a bounded read-ahead on CPU."""
    pending = {}

    def load(frame):
        stamp, name = seq.rows[frame]
        return seq.load(int(stamp), name)

    @lru_cache(maxsize=10)
    def maps(frame):
        if not 0 <= frame < frames:
            raise IndexError("Depth frame outside selected range")
        if pool is None:
            return load(frame)
        # Backward checks may request i+1, then revisit i from the LRU.
        for key in list(pending):
            if not frame <= key < frame + 4:
                pending.pop(key).cancel()
        for key in range(frame, min(frame + 4, frames)):
            if key not in pending:
                pending[key] = pool.submit(load, key)
        return pending.pop(frame).result()

    return maps


def run(
    c,
    out,
    *,
    gyro_enabled,
    detector_segments=False,
    motion_groups=False,
    gyro_xy_only=False,
    legacy_rosario_depth=False,
    native_trajectory=None,
    depth_pool=None,
    RGBDSequence,
    OnlineDepthSequence,
    sample_maps,
):
    ds = c["dataset"]
    args = c["argv"]
    get = lambda key: args[args.index(key) + 1]
    cache = Path(get("--cache-in"))
    root = Path(get("--asl"))
    config_bytes = Path(c["config"]).read_bytes()
    if hashlib.sha256(config_bytes).hexdigest() != c["config_sha256"]:
        raise ValueError("IMU configuration differs from the frozen plan")
    cfg = json.loads(config_bytes)
    raw = Path(cfg["imu_csv"])
    if hashlib.sha256(raw.read_bytes()).hexdigest() != cfg["imu_sha256"]:
        raise ValueError("IMU measurements differ from the frozen input")
    imu = np.loadtxt(raw, delimiter=",", comments="#", ndmin=2)
    timestamps = imu[:, 0] * 1e-9 + cfg["time_offset_s"]
    calibrated_models = {
        "m3ed": "m3ed_tree_tunnel_disparity_plus_1.5px_v1",
        "rosario": "rosario_sequence03_rectified_rays_v1",
    }
    expected = (
        None if ds == "rosario" and legacy_rosario_depth else calibrated_models.get(ds)
    )
    provider = OnlineDepthSequence if expected else RGBDSequence
    seq = provider(
        str(root),
        z_min=0.3,
        z_max=float(get("--z-max")),
        sigma_abs_m=0.03,
        sigma_rel=0.02,
        max_dt_ms=float(get("--depth-max-dt-ms")),
        missing_policy="visual",
        edge_relative=0.1,
        max_precision=1e6,
        noise_model="disparity",
        sigma_disp_px=0.5,
    )
    if expected and seq.identity.get("depth_geometry") != expected:
        raise ValueError(f"{ds} depth manifest did not activate {expected}")
    stamps = np.array([int(t) * 1.0e-9 for t, _ in seq.rows[: c["frames"]]])
    if len(stamps) != c["frames"] or not np.all(np.diff(stamps) > 0):
        raise ValueError(
            "Requested input coverage requires a complete increasing camera clock"
        )
    packets, expected_last = cached_packets(cache, len(stamps))
    cal = seq.intrinsics
    H, W = seq.shape
    K = np.array([[cal["fx"], 0, cal["cx"]], [0, cal["fy"], cal["cy"]], [0, 0, 1.0]])
    Tbc = np.array(cfg["T_imu_cam"])
    refinement = (
        NativeTranslation(native_trajectory, Tbc) if native_trajectory is not None else None
    )
    initial = np.array(cfg["gyro_bias_rad_s"])
    prior = np.eye(3) * cfg["gyro_bias_sigma"] ** 2
    posterior_mean = initial.copy()
    posterior_cov = prior.copy()
    last_state_time = None
    world = np.eye(4)
    trajectory = []
    block = []
    indices = []
    last = -1
    segments = []
    blocks = []
    splits = []
    memberships = []

    maps = depth_reader(seq, len(stamps), depth_pool)

    def emit(idx):
        body = world @ np.linalg.inv(Tbc)
        trajectory.append(
            [stamps[idx], *body[:3, 3], *Rotation.from_matrix(body[:3, :3]).as_quat()]
        )

    def flush():
        nonlocal world, posterior_mean, posterior_cov, last_state_time
        if not block:
            return
        active = bool(
            gyro_enabled and stamps[indices[0]] >= cfg["bias_available_after_s"]
        )
        center = 0.5 * (stamps[indices[0]] + stamps[indices[-1] + 1])
        dt = 0.0 if last_state_time is None else center - last_state_time
        propagated = (
            posterior_cov + np.eye(3) * cfg["noise"]["gyro_bias_walk"] ** 2 * dt
        )
        if motion_groups:
            poses, bias, stats = solve_block(
                block, K, Tbc[:3, :3], posterior_mean, propagated, use_gyro=active
            )
            if active:
                cov = conditional_bias_covariance(
                    block, poses, bias, Tbc[:3, :3], K, propagated
                )
        else:
            first, end = indices[0] - start, indices[-1] + 2 - start
            if not (0 <= first < end <= len(tracks)):
                raise ValueError(
                    f"No joint track packet covers inputs {indices} in packet {fid}"
                )
            depths = [maps(j) for j in range(indices[0], indices[-1] + 2)]
            poses, bias, cov, stats = landmark_block.solve(
                block,
                tracks[first:end],
                visible[first:end],
                q[:, 0] - first,
                depths,
                K,
                Tbc[:3, :3],
                posterior_mean,
                propagated,
                sample_maps,
                active,
                query_pixels=q[:, 1:3] if detector_segments else None,
            )
        if active:
            posterior_cov = cov
            posterior_mean = bias.copy()
            last_state_time = center
        blocks.append(
            dict(
                first=indices[0],
                tracker_last_frame=start + len(tracks) - 1,
                end=indices[-1] + 1,
                bias=bias.tolist(),
                sigma=np.sqrt(np.diag(posterior_cov)).tolist(),
                gyro=active,
                **stats,
            )
        )
        if not trajectory:
            emit(indices[0])
        if motion_groups:
            for idx, T, pair in zip(indices, poses, block):
                world = world @ (T if pair.backward else np.linalg.inv(T))
                emit(idx + 1)
        else:
            origin = world.copy()
            for idx, T in zip(indices, poses[1:]):
                world = origin @ np.linalg.inv(T)
                emit(idx + 1)
        block.clear()
        indices.clear()

    for path in packets:
        fid = int(path.stem.split("_")[-1])
        with np.load(path) as data:
            q = data["queries"][0]
            tracks = data["tracks"][0]
            visible = data["visibility"][0] > 0.5
        start = fid - len(tracks)
        for i in range(max(start, last + 1, 0), min(fid - 1, len(stamps) - 1)):
            if last >= 0 and i != last + 1:
                raise ValueError(f"Internal missing prediction pair at {i}")
            qt = i - start
            u = tracks[qt]
            v = tracks[qt + 1]
            mask = visible[qt] & visible[qt + 1]
            for xy in [u, v]:
                mask &= (
                    np.isfinite(xy).all(1)
                    & (xy[:, 0] >= 20)
                    & (xy[:, 0] < W - 20)
                    & (xy[:, 1] >= 20)
                    & (xy[:, 1] < H - 20)
                )

            def depth_anchors(frame, source):
                rho, prec, ok = sample_maps(*maps(frame), source)
                idx = np.flatnonzero(mask & ok)
                if len(idx):
                    cell = (source[idx, 1] // 16).astype(int) * ((W + 15) // 16) + (
                        source[idx, 0] // 16
                    ).astype(int)
                    idx = idx[
                        np.lexsort((idx, np.abs(q[idx, 0] - (frame - start)), cell))
                    ]
                    _, first = np.unique(
                        np.floor(source[idx] / 16).astype(int),
                        axis=0,
                        return_index=True,
                    )
                    idx = idx[np.sort(first)]
                return rho, prec, idx

            rho, prec, idx = depth_anchors(i, u)
            backward = False
            if len(idx) < 6:
                reverse_rho, reverse_prec, reverse_idx = depth_anchors(i + 1, v)
                if len(reverse_idx) > len(idx):
                    u, v = v, u
                    rho, prec, idx = reverse_rho, reverse_prec, reverse_idx
                    backward = True
            a, b = stamps[i : i + 2]
            lo = np.searchsorted(timestamps, a, side="right") - 1
            hi = np.searchsorted(timestamps, b, side="left")
            knots = np.r_[a, timestamps[lo + 1 : hi], b]
            ids = np.searchsorted(timestamps, knots[:-1], side="right") - 1
            active = a >= cfg["bias_available_after_s"]
            covered = (
                lo >= 0
                and hi < len(timestamps)
                and max(knots[1:] - timestamps[ids]) <= cfg["max_gap_s"] + 1e-9
            )
            if len(idx) < (3 if active else 6) or (active and not covered):
                if last >= 0:
                    raise ValueError(
                        f"Unobservable interior pair at {i}: anchors={len(idx)},IMU={covered}"
                    )
                continue
            if (
                indices
                and (stamps[indices[0]] >= cfg["bias_available_after_s"]) != active
            ):
                flush()
            if not covered:
                ids = np.array([0])
                knots = np.array([a, b])
            sigma = np.sqrt(
                cfg["gyro_density"] ** 2 * (b - a) + cfg["rotation_floor_rad"] ** 2
            )
            source_uv, target_uv = u[idx].astype(float), v[idx].astype(float)
            pair = Pair(
                source_uv,
                target_uv,
                rho[idx],
                prec[idx],
                imu[ids, 1:4],
                np.diff(knots),
                sigma,
                backward,
                gyro_xy_only=gyro_xy_only,
            )
            segments.append((i, fid, len(idx)))
            last = i
            if refinement is not None:
                refinement.observe(a, b, pair, K, W, H)
                continue
            if motion_groups:
                weights, seed, split = fit_groups(pair, K, W, H)
                if np.any(weights < 1.0):
                    pair.scene_weight = weights
                    pair.scene_seed = seed
                splits.append(split)
                memberships.append(np.mean(weights))
            block.append(pair)
            indices.append(i)
            if len(block) >= 6:
                flush()
    flush()
    if not segments or segments[-1][0] + 1 != expected_last:
        raise ValueError(
            f"Estimator failed to reach the declared final input {expected_last}"
        )
    if refinement is not None:
        tr = refinement.trajectory()
        np.savetxt(out / "traj_tum.txt", tr, fmt="%.12f")
        return tr, dict(
            method="offline projected metric translation with fixed native rotations",
            poses=len(tr),
            frames=c["frames"],
            evaluated_pairs=len(refinement.times) - 1,
            two_motion_pairs=refinement.splits,
            first_refined_time=float(refinement.times[0]),
            last_refined_time=float(refinement.times[-1]),
            depth_geometry=expected or "raw",
            depth_manifest_sha256=seq.identity["manifest_sha256"],
        )
    tr = np.asarray(trajectory)
    assert len(tr) > 2 and np.all(np.diff(tr[:, 0]) > 0) and np.isfinite(tr).all()
    np.savetxt(out / "traj_tum.txt", tr, fmt="%.12f")
    (out / "blocks.json").write_text(json.dumps(blocks))
    scope = dict(
        depth_geometry=expected or "raw",
        depth_manifest_sha256=seq.identity["manifest_sha256"],
        gyro_factor_axes=("imu_xy" if gyro_xy_only else "xyz")
        if gyro_enabled
        else "off",
        first_input=int(segments[0][0]),
        last_input=int(segments[-1][0] + 1),
        poses=len(tr),
        frames=c["frames"],
        maximum_first_increment_delay_frames=max(
            b["tracker_last_frame"] - b["first"] - 1 for b in blocks
        ),
        maximum_seed_tracker_lookahead_frames=max(
            fid - 2 - i for i, fid, n in segments
        ),
        median_anchors=float(np.median([n for _, _, n in segments])),
        blocks=len(blocks),
        estimated_bias_blocks=sum(b["gyro"] for b in blocks),
    )
    if motion_groups:
        scope.update(
            two_motion_fraction=float(np.mean(splits)),
            mean_scene_membership=float(np.mean(memberships)),
        )
    return tr, scope


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", required=True, type=Path)
    parser.add_argument(
        "--runtime-root",
        type=Path,
        help="Directory containing runtime/ and late/. Defaults to the plan directory.",
    )
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--out", required=True, type=Path)
    gyro = parser.add_mutually_exclusive_group()
    gyro.add_argument("--visual-only", action="store_true")
    gyro.add_argument(
        "--gyro-xy-only",
        action="store_true",
        help="Project the relative rotation innovation onto IMU X and Y; integrate the original three-axis samples.",
    )
    parser.add_argument(
        "--legacy-rosario-depth",
        action="store_true",
        help="Replay the original uncorrected Rosario depth maps.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--motion-groups",
        action="store_true",
        help="Estimate one or two spatially supported motion modes before the shared pose/bias solve.",
    )
    modes.add_argument(
        "--detector-segments",
        action="store_true",
        help="Use each track from detection through the next query frame.",
    )
    modes.add_argument(
        "--refine-native-translation", type=Path, metavar="TUM",
        help="Offline translation refinement of saved T_world_imu poses on the camera clock.",
    )
    parser.add_argument("--prefetch-depth", action="store_true",
                        help="Read up to four depth maps ahead during translation refinement")
    args = parser.parse_args()
    if args.prefetch_depth and not args.refine_native_translation:
        parser.error("--prefetch-depth requires --refine-native-translation")
    if args.refine_native_translation and (args.visual_only or args.gyro_xy_only):
        parser.error("The gyro configuration is already determined by the supplied native poses")
    base = (args.runtime_root or args.plan.parent).resolve()
    sys.path[:0] = [str(base / "late"), str(base / "runtime")]
    from rgbd_inputs import RGBDSequence
    from online_depth import OnlineDepthSequence
    from temporal_depth import sample_maps

    cv2.setNumThreads(1)
    cases = [
        c
        for c in json.loads(args.plan.read_text())["cases"]
        if c["dataset"] == args.dataset
    ]
    if len(cases) != 1:
        parser.error("Plan must contain exactly one matching dataset")
    native = (
        np.loadtxt(args.refine_native_translation, ndmin=2)
        if args.refine_native_translation else None
    )
    args.out.mkdir(parents=True, exist_ok=False)
    with (ThreadPoolExecutor(2) if args.prefetch_depth else nullcontext()) as pool:
        _, scope = run(
            cases[0],
            args.out,
            gyro_enabled=not args.visual_only,
            detector_segments=args.detector_segments,
            motion_groups=args.motion_groups,
            gyro_xy_only=args.gyro_xy_only,
            legacy_rosario_depth=args.legacy_rosario_depth,
            native_trajectory=native,
            depth_pool=pool,
            RGBDSequence=RGBDSequence,
            OnlineDepthSequence=OnlineDepthSequence,
            sample_maps=sample_maps,
        )
    (args.out / "scope.json").write_text(json.dumps(scope, indent=2))


if __name__ == "__main__":
    main()
