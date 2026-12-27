"""Use the coherent native factor on the qualified calibrated M3ED backbone.

Preserves frozen query/tracker code, calibrated input-depth provider and the
as-emitted output contract. Replaces old depth gates with the same revision
likelihood as other datasets: this is a full method change, not a gyro ablation.
"""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import shutil
from .prepare import once
from .restore_late import CONTROLLED, ONLINE_DEPTH


def prepare(source, backend, out):
    source = Path(source).resolve()
    backend = Path(backend).resolve()
    out = Path(out).absolute()
    if out.exists() or any(p == out or p in out.parents for p in [source, backend]):
        raise ValueError("New runtime outside source required")
    for name, digest in [
        ("leapvo-controlled.py", CONTROLLED),
        ("online_depth.py", ONLINE_DEPTH),
    ]:
        if hashlib.sha256((source / name).read_bytes()).hexdigest() != digest:
            raise ValueError("Qualified M3ED backbone hash differs: " + name)
    code = (source / "late-entry.py").read_text()
    code = once(
        code,
        '    LV.BA = timed(make_ba(ba_mod, slam), "ba")',
        """    slam.joint_revision_model=None
    if os.environ.get('VIO_JOINT_MEASUREMENT_CONFIG'):
        if (slam.gyro_bias_ba is None or a.mode!='rgbd' or a.track_filter!='common' or a.tracker!='cached'
                or a.rgbd_depth_observations!='tracked' or a.ba_selection!='none'
                or a.depth_prior_policy!='baseline' or a.adaptive_scale_schedule or a.dump_ba_every
                or any(getattr(a,name,None) for name in ['graph_imu_config','rotation_imu_config',
                    'track_gyro_config','graph_gyro_config','track_image_refine'])
                or getattr(a,'track_depth_confidence_min',None) is not None):
            raise ValueError('Revision model requires only cached RGB-D/common tracked depth + native gyro sidecar; no extra graph, refinement, selection, confidence or legacy audit')
        from revision_model import RevisionModel
        from temporal_depth import geometry
        with open(os.environ['VIO_JOINT_MEASUREMENT_CONFIG']) as stream: measurement_config=json.load(stream)
        slam.joint_revision_model=RevisionModel(slam,measurement_config,depth_geometry=geometry,
            out=a.out,edge_relative=a.depth_edge_relative)
        from revision_ba import make_ba as revision_make_ba
        LV.BA=timed(revision_make_ba(ba_mod,slam),'ba')
    else:
        LV.BA = timed(make_ba(ba_mod, slam), "ba")""",
    )
    code = once(
        code,
        "                   tracked_depth=(slam.tracked_depth.summary if hasattr(slam, 'tracked_depth') else None),",
        """                   tracked_depth=(slam.tracked_depth.summary if hasattr(slam, 'tracked_depth') else None),
                   joint_measurement_model=slam.joint_revision_model.summary if slam.joint_revision_model is not None else None,
                   gyro_bias_ba=slam.gyro_bias_ba.summary if slam.gyro_bias_ba is not None else None,""",
    )
    tree = ast.parse((backend / "leap_stereo.py").read_text())
    functions = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef) and n.name in ["make_ba", "joint_imu_active"]
    ]
    if len(functions) != 2 or "revision.bind_objective" not in ast.unparse(
        functions[-1]
    ):
        raise ValueError("Prepared coherent native BA backend required")
    ba = (
        "import math,os,json,time\nimport numpy as np\nimport torch\n"
        + ast.unparse(ast.Module(body=functions, type_ignores=[]))
        + "\n"
    )
    ast.parse(code)
    ast.parse(ba)
    shutil.copytree(
        source, out, ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache")
    )
    shutil.copytree(
        backend,
        out / "code/methods/leapvo",
        dirs_exist_ok=True,
        ignore=shutil.ignore_patterns("__pycache__", ".pytest_cache"),
    )
    (out / "late-entry.py").write_text(code)
    (out / "revision_ba.py").write_text(ba)
    manifest = {
        str(p.relative_to(out)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in out.rglob("*.py")
    }
    receipt = dict(
        scope="Coherent native revision model with original calibrated M3ED input geometry and controlled frontend; original late depth gating replaced by joint likelihood",
        controlled_visual_source_verified=True,
        online_depth_source_verified=True,
        runtime_sha256=manifest,
    )
    (out / "revision-preparation.json").write_text(json.dumps(receipt, indent=2))
    return receipt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", required=True)
    p.add_argument("--backend", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    print(json.dumps(prepare(a.source, a.backend, a.out), indent=2))


if __name__ == "__main__":
    main()
