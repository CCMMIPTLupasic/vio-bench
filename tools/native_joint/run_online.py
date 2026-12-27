"""One process per RGB-D stream. Use a prepared native_joint entry and real models."""
import argparse
import json
import os
from pathlib import Path
import runpy
import sys
import tempfile

from .prepare_online import instrument, with_short_scale


def render(entry, directory, *, early_stereo=False, short_scale=False):
    """Build an isolated launcher without changing the prepared native runtime."""
    entry = Path(entry).resolve()
    if entry.name not in ("entry.py", "late_entry.py"):
        raise ValueError("Expected the prepared entry.py or late_entry.py")
    late = entry.name == "late_entry.py"
    source = entry.parent / ("late-entry.py" if late else "shared.py")
    body = source.read_text()
    if late:
        # Allow CT3 for the joint revision model only. Keep the restrictions
        # for independent cached-only diagnostics in the native entry.
        body = body.replace("or a.track_filter!='common' or a.tracker!='cached'",
                            "or a.track_filter!='common' or a.tracker not in ('cotracker3','cached')")
    body = body.replace("torch.backends.cudnn.benchmark = True",
                        "torch.backends.cudnn.benchmark = False")
    patch = directory / source.name
    if late and short_scale:
        # The late entry loads BA from its own prepared module.
        ba = directory / "revision_ba.py"
        ba.write_text(with_short_scale((entry.parent / ba.name).read_text()))
        token = "from revision_ba import make_ba as revision_make_ba"
        if body.count(token) != 1:
            raise ValueError("Expected the late revision BA import")
        body = body.replace(token, f"import runpy\n        revision_make_ba = runpy.run_path({str(ba)!r})['make_ba']")
    patch.write_text(instrument(body, late=late, early_stereo=early_stereo,
                                short_scale=short_scale))
    launcher = entry.read_text()
    token = "H/'late-entry.py'" if late else 'here/"shared.py"'
    if token not in launcher or launcher.count("Path(__file__).resolve().parent") != 1:
        raise ValueError("Use the native entry generated with --reuse-depth")
    launcher = launcher.replace(token, repr(str(patch)))
    launcher = launcher.replace("Path(__file__).resolve().parent",
                                f"Path({str(entry.parent)!r})")
    wrapper = directory / entry.name
    wrapper.write_text(launcher)
    return wrapper


def run(entry, args, settings, *, early_stereo=False):
    """CLI execution only. The upstream module loader modifies sys.meta_path."""
    entry = Path(entry).resolve()
    if any(item.split("=", 1)[0] in ("--cache-in", "--points-in", "--save-front-cache")
           for item in args):
        raise ValueError("Live inference needs uncached images and in-memory tracks")
    sys.path.insert(0, str(entry.parent))
    os.environ["VIO_ONLINE"] = json.dumps(settings)
    with tempfile.TemporaryDirectory(prefix="vio-stream-") as directory:
        wrapper = render(entry, Path(directory), early_stereo=early_stereo,
                         short_scale=settings.get("short_scale", False))
        sys.argv = [str(wrapper), *args]
        runpy.run_path(str(wrapper), run_name="__main__")


PROFILES = {
    "balanced": dict(iterations=4, window=10, patches=100, ba_iters=2, backward=False,
                     anchor_lag=14),
    "fast": dict(iterations=3, window=8, patches=100, ba_iters=2, backward=False,
                 anchor_lag=14),
    "bidirectional": dict(iterations=4, window=12, patches=49, ba_iters=2, backward=True,
                          anchor_lag=0),
}


PROFILES["balanced-horizon"] = PROFILES["balanced"].copy()
PROFILES["balanced-tilt"] = PROFILES["balanced"].copy()
PROFILES["balanced-turn"] = PROFILES["balanced"].copy()
PROFILES["balanced-turn-check"] = PROFILES["balanced"].copy()
PROFILES["balanced-velocity"] = PROFILES["balanced"].copy()
PROFILES["balanced-observer"] = PROFILES["balanced"].copy()
PROFILES["balanced-continuity"] = PROFILES["balanced"].copy()


def stream_tuning(profile):
    if profile == "balanced-continuity":
        return dict(stream_tuning("balanced-observer"), scale_continuity=True)
    if profile == "balanced-observer":
        return dict(stream_tuning("balanced-velocity"), tilt_observer=True)
    if profile == "balanced-velocity":
        return dict(stream_tuning("balanced-turn-check"), velocity_window=True)
    if profile == "balanced-turn-check":
        return dict(stream_tuning("balanced-turn"), confirm_turn=True)
    if profile == "balanced-turn":
        return dict(stream_tuning("balanced-tilt"), ray_power=1., turn_gain=True)
    if profile == "balanced-tilt":
        return dict(stream_tuning("balanced-horizon"), gyro_tilt=True)
    if profile == "balanced-horizon":
        return dict(stream_tuning("balanced"), reference_tau_s=15., propagate_scale=True)
    if profile == "balanced":
        return dict(bias_warmup=25, tilt_speed_mps=3., preferred_tracks=32)
    return {}


def parameters(profile, overrides):
    settings = PROFILES[profile].copy()
    for key in settings:
        if overrides.get(key) is not None:
            settings[key] = overrides[key]
    p = settings["patches"]
    lag = settings["anchor_lag"]
    if p <= 0 or int(p**.5)**2 != p or not 1 <= settings["iterations"] <= 12:
        raise ValueError("Choose a square point count and 1–12 CT3 iterations")
    if lag < 0 or lag % 2 or lag > 16:
        raise ValueError("Use an even anchor lag of 0–16 frames")
    if overrides.get("first_estimate"):
        if overrides.get("anchor_lag"):
            raise ValueError("Choose either first-estimate or a lagged anchor")
        settings["anchor_lag"] = 0
    if stream_tuning(profile).get("propagate_scale") and not settings["anchor_lag"]:
        raise ValueError("The horizon profile requires a lagged anchor")
    return settings


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--entry", type=Path, required=True)
    parser.add_argument("--gyro-config", type=Path, required=True)
    parser.add_argument("--measurement-config", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--profile", choices=tuple(PROFILES), default="fast")
    parser.add_argument("--iterations", type=int)
    parser.add_argument("--window", type=int, choices=[8, 10, 12])
    parser.add_argument("--patches", type=int)
    parser.add_argument("--ba-iters", type=int)
    parser.add_argument("--backward", action=argparse.BooleanOptionalAction)
    parser.add_argument("--torch-sampler", action="store_true")
    parser.add_argument("--first-estimate", action="store_true")
    parser.add_argument("--right", type=Path, help="Rectified cam1/data directory for live SGBM")
    parser.add_argument("--observer-steps", choices=("split", "vector", "endpoint"),
                        help="Allow separate length or 3D corrections in balanced-observer")
    parser.add_argument("--observer-motion", choices=("length", "layers", "depth", "depth-mean"),
                        help="Experimental motion likelihood in balanced-observer's joint scale update")
    parser.add_argument("--short-scale", action="store_true",
                        help="Soft adjacent camera length factors from KLT, stereo and gyro (requires --right)")
    parser.add_argument("--early-stereo", nargs="?", type=float, const=0.5,
                        choices=(0.25, 0.5), default=False,
                        help="Scale stereo precision at birth and up to three frames away "
                             "(bare flag uses 0.5, omitted keeps full precision)")
    parser.add_argument("--disparity-bias", choices=("observe", "apply"),
                        help="Experimental residual stereo calibration for balanced-observer")
    parser.add_argument("--stereo-prefetch", type=int, choices=(1, 2), default=1,
                        help="Maximum number of stereo pairs submitted to the CPU loader")
    parser.add_argument("--anchor-lag", type=int)
    parser.add_argument("--pace", action="store_true")
    parser.add_argument("--limit-mib", type=int, default=4096)
    parser.add_argument("native", nargs=argparse.REMAINDER,
                        help="After -- pass prepared camera, weights and calibration arguments")
    a = parser.parse_args()
    try:
        vars(a).update(parameters(a.profile, vars(a)))
    except ValueError as exc:
        parser.error(str(exc))
    if not a.native or a.native[0] != "--":
        parser.error("Pass native input arguments after --")
    if a.out.exists():
        parser.error("Choose a new output directory")
    if a.observer_steps:
        if a.profile != "balanced-observer" or a.disparity_bias:
            parser.error("--observer-steps requires balanced-observer without --disparity-bias")
    if a.observer_motion:
        if a.profile != "balanced-observer":
            parser.error("--observer-motion requires --profile balanced-observer")
        if a.disparity_bias or a.short_scale:
            parser.error("--observer-motion shares measurements with --short-scale and --disparity-bias; choose one")
    if a.short_scale and not a.right:
        parser.error("--short-scale needs --right")
    if not a.right and a.stereo_prefetch != 1:
        parser.error("--stereo-prefetch needs --right")
    if a.disparity_bias and (not a.right or a.profile != "balanced-observer"):
        parser.error("--disparity-bias requires --right and --profile balanced-observer")
    args = a.native[1:]
    gyro = str(a.gyro_config.resolve(strict=True))
    measurement = str(a.measurement_config.resolve(strict=True))
    options = dict(config=gyro, iterations=a.iterations, window=a.window,
                   stream_tuning=stream_tuning(a.profile),
                   backward=a.backward, triton=not a.torch_sampler, pace=a.pace,
                   first_estimate=a.first_estimate, anchor_lag=a.anchor_lag,
                   right=str(a.right) if a.right else None, stereo_prefetch=a.stereo_prefetch)
    if a.observer_steps:
        options["stream_tuning"]["observer_steps"] = a.observer_steps
    if a.observer_motion:
        options["observer_motion"] = a.observer_motion
    if a.short_scale:
        options["short_scale"] = True
    if a.disparity_bias:
        options["disparity_bias"] = a.disparity_bias
    flags = {"--out": str(a.out.resolve()), "--ba-iters": str(a.ba_iters),
             "--patches": str(a.patches), "--select": "superpoint",
             "--tracker": "cotracker3", "--image-channels": "gray"}
    if a.entry.name == "late_entry.py":
        options["start_time"] = 4.08-1e-9
        os.environ["VIO_GYRO_BIAS_CONFIG"] = gyro
        os.environ["VIO_JOINT_MEASUREMENT_CONFIG"] = measurement
    else:
        flags.update({"--gyro-bias-ba-config": gyro, "--joint-measurement-config": measurement})
    if any(v.split("=", 1)[0] in flags for v in args):
        parser.error("Do not duplicate online options in the native arguments")
    args += [v for pair in flags.items() for v in pair]
    import torch

    fraction = a.limit_mib*2**20/torch.cuda.get_device_properties(0).total_memory
    if not 0 < fraction <= 1:
        parser.error("Invalid GPU allocator limit")
    torch.cuda.set_per_process_memory_fraction(fraction, device=0)
    run(a.entry, args, options, early_stereo=a.early_stereo)


if __name__ == "__main__":
    main()
