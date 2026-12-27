"""Small deterministic tests of the exact hooks in both uploaded GPU bundles."""

import sys
import types
from dataclasses import dataclass
from pathlib import Path
from zipfile import ZipFile

import pytest
import torch


@dataclass
class Observations:
    covariance_px2: torch.Tensor
    valid_revision_count: torch.Tensor


class Model:
    packet_motion = True
    sigma = 1.0

    def __init__(self):
        self.summary = {}
        self.buffer = None
        self.kk = torch.tensor([10, 14, 10, 14, 10, 14])
        self.ii = torch.tensor([0, 0, 0, 0, 0, 0])
        self.jj = torch.tensor([0, 0, 2, 2, 4, 4])
        self.raw = torch.ones((6, 2))
        self.orig = Observations(
            torch.eye(2).repeat(6, 1, 1), torch.tensor([2, 2, 2, 2, 1, 1])
        )
        self.orig.covariance_px2[2, 0, 0] = 5.0
        self.orig.covariance_px2[3, 1, 1] = 3.0
        self.calls = 0

    def select(self):
        self.o = self.orig
        self.membership = torch.full((6,), 0.8)
        return self.raw

    def rows(self):
        self.calls += 1
        self.pixel_support = torch.ones(6, dtype=torch.bool)
        self.depth_support = torch.zeros(6, dtype=torch.bool)
        res = torch.ones((1, 6, 3, 1))
        res[0, :, :2, 0] = self.o.covariance_px2.diagonal(dim1=1, dim2=2).reciprocal()
        w = torch.ones_like(res)
        mat = torch.ones((1, 6, 3, 6))
        return res, mat, mat, None, w


def configured(bundle, mode, monkeypatch):
    frontend = types.SimpleNamespace(install=lambda s: None)
    joint = types.ModuleType("tools.native_joint")
    joint.sparse_frontend = frontend
    monkeypatch.setitem(sys.modules, "tools.native_joint", joint)
    g = {"__name__": "usage_probe"}
    with ZipFile(Path(__file__).parent / (bundle + ".zip")) as z:
        exec(compile(z.read("hook.py"), "hook.py", "exec"), g)
    model = Model()
    g["install"](mode)
    frontend.install(types.SimpleNamespace(joint_revision_model=model))
    model.select()
    return model


@pytest.mark.parametrize(
    "mode", ["shuffle", "amplified", "pooled", "probe", "fresh", "placebofresh"]
)
def test_uploaded_hook(mode, monkeypatch):
    m = configured("u2" if mode.endswith("fresh") else "u1", mode, monkeypatch)
    C = m.o.covariance_px2
    if mode == "probe":
        result = m.rows()
        assert m.calls == 2
        assert torch.isclose(result[0][0, 2, 0, 0], torch.tensor(0.2))
        assert m.summary["spread_probe"]["latest"]["trans_change"] == 0.0
        assert m.summary["spread_probe"]["all"]["trans_change"] > 0.0
        assert m.o is m.orig
    if mode == "pooled":
        expected = 0.8 * torch.tensor([1, 1, 2 / 3, 0.75, 2 / 3, 0.75])
        torch.testing.assert_close(m.membership, expected)
        m.select()
        torch.testing.assert_close(m.membership, expected)
    if mode == "amplified":
        assert C[2, 0, 0] == 65 and C[3, 1, 1] == 33
    if mode == "shuffle":
        torch.testing.assert_close(C[2], m.orig.covariance_px2[3])
        torch.testing.assert_close(C[3], m.orig.covariance_px2[2])
    if mode.endswith("fresh"):
        torch.testing.assert_close(C[4], torch.eye(2) * (3 if mode == "fresh" else 2))
        assert m.summary["borrow"]["used"] == 2
    torch.testing.assert_close(m.orig.covariance_px2[4], torch.eye(2))
