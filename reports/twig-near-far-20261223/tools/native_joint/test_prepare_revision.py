import ast
import zipfile
from pathlib import Path
import pytest
from tools.native_joint.prepare import patch
from tools.native_joint.prepare_revision import patch_runner, patch_gyro, prepare


def test_frozen_native_runtime_supports_new_model_and_exact_joint_step(tmp_path):
    here = Path(__file__).parent
    with zipfile.ZipFile(here / "reference-runtime-20261211.zip") as z:
        z.extractall(tmp_path / "input")
    root = tmp_path / "input/runtime"
    p = root / "leap_stereo.py"
    p.write_text(patch(p.read_text()))
    receipt = prepare(root, tmp_path / "output")
    s = (tmp_path / "output/leap_stereo.py").read_text()
    g = (tmp_path / "output/gyro_bias_ba.py").read_text()
    ast.parse(s)
    ast.parse(g)
    assert "alpha*w - block_matmul" in s
    assert "jacobian=False,valid=True" in s
    assert "revision.rows(poses,patches,intrinsics,r[...,0],Ji,Jj,Jz,v)" in s
    assert "visual_cost(alpha)+sum(f.error(v)" in g
    assert len(receipt["runtime_sha256"]) > 100
    with pytest.raises(ValueError):
        patch_runner(s)
    with pytest.raises(ValueError):
        patch_gyro(g)
