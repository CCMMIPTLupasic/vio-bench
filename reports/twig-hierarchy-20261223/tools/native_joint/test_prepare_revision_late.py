import ast
import os
from pathlib import Path
from types import SimpleNamespace
import zipfile
import pytest
from tools.native_joint.prepare import prepare as clock
from tools.native_joint.prepare_revision import prepare as revision
from tools.native_joint.restore_late import prepare_late
from tools.native_joint.prepare_revision_late import prepare


def test_qualified_m3ed_geometry_and_frontend_are_preserved_with_shared_factor(
    tmp_path, monkeypatch
):
    here = Path(__file__).parent
    with zipfile.ZipFile(here / "reference-runtime-20261211.zip") as z:
        z.extractall(tmp_path / "original")
    with zipfile.ZipFile(here / "reference-live-late-20261208.zip") as z:
        z.extractall(tmp_path / "frozen")
    clock(tmp_path / "original/runtime", tmp_path / "clocked")
    revision(tmp_path / "clocked", tmp_path / "new-backend")
    prepare_late(tmp_path / "clocked", tmp_path / "frozen", tmp_path / "old-late")
    receipt = prepare(
        tmp_path / "old-late", tmp_path / "new-backend", tmp_path / "new-late"
    )
    out = tmp_path / "new-late"
    src = tmp_path / "old-late"
    assert (
        receipt["controlled_visual_source_verified"]
        and receipt["online_depth_source_verified"]
    )
    for name in ["leapvo-controlled.py", "online_depth.py", "late_entry.py"]:
        assert (out / name).read_bytes() == (src / name).read_bytes()
    s = (out / "revision_ba.py").read_text()
    assert "revision.rows(" in s and "alpha * w" in s
    assert (out / "code/methods/leapvo/gyro_bias_ba.py").read_bytes() == (
        tmp_path / "new-backend/gyro_bias_ba.py"
    ).read_bytes()
    # Execute only the actual opt-in guard to verify legacy flags cannot silently
    # bypass the shared likelihood or add terms absent from exact acceptance.
    tree = ast.parse((out / "late-entry.py").read_text())
    main = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "main"
    )
    guard = next(
        n
        for n in main.body
        if isinstance(n, ast.If)
        and "VIO_JOINT_MEASUREMENT_CONFIG" in ast.unparse(n.test)
    )
    monkeypatch.setenv("VIO_JOINT_MEASUREMENT_CONFIG", "/test/config.json")
    base = dict(
        mode="rgbd",
        track_filter="common",
        tracker="cached",
        rgbd_depth_observations="tracked",
        ba_selection="none",
        depth_prior_policy="baseline",
        adaptive_scale_schedule=None,
        dump_ba_every=0,
    )
    for key, value in [
        ("graph_imu_config", "x"),
        ("rotation_imu_config", "x"),
        ("track_gyro_config", "x"),
        ("track_image_refine", True),
        ("track_depth_confidence_min", 0.7),
        ("rgbd_depth_observations", "birth"),
        ("ba_selection", "information"),
    ]:
        a = SimpleNamespace(**dict(base, **{key: value}))
        with pytest.raises(ValueError, match="Revision model requires"):
            exec(
                compile(ast.Module(body=[guard], type_ignores=[]), "guard", "exec"),
                dict(os=os, slam=SimpleNamespace(gyro_bias_ba=object()), a=a),
            )
