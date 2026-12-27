import numpy as np
import pytest
from scipy.spatial.transform import Rotation
from .short_scale import measure, ShortScale
from types import SimpleNamespace
import torch


def test_forward_reverse_offset():
    rng = np.random.default_rng(42)
    f = 310.0
    K = np.diag([f, f, 1.0])
    R = Rotation.from_rotvec([0.01, -0.03, 0.04]).as_matrix()
    d = np.array([0.12, -0.05, 0.55])
    a = rng.uniform([-0.7, -0.45, 1.0], [0.7, 0.45, 1.0], (320, 3)) * rng.uniform(
        4.0, 25.0, (320, 1)
    )
    b = (a - d) @ R

    def uv(p):
        return p[:, :2] * f / p[:, 2:]

    rows = np.vstack(
        [
            np.column_stack(
                [np.full(len(a), i), np.full(len(a), 1 - i), uv(p), uv(q), 1 / p[:, 2]]
            )
            for i, p, q in [(0, a, b), (1, b, a)]
        ]
    )
    truth = np.linalg.norm(d)
    for r in (rows[:320], rows[320:], rows):
        value, prec = measure(r, K, 63.0, R, True)
        assert prec > 0 and value == pytest.approx(truth, abs=1.0e-6)
    for offset in (-0.6, 0.6):
        trial = rows.copy()
        trial[:, 6] += offset / 63.0
        shifted = measure(trial, K, 63.0, R, False)[0]
        corrected = measure(trial, K, 63.0, R, True)[0]
        assert abs(corrected - truth) < abs(shifted - truth)
    assert measure(rows[:2], K, 63.0, R, True) == (0.0, 0.0)


class Poses:
    def __init__(self, mat):
        self.mat = mat

    def __getitem__(self, key):
        return Poses(self.mat[key])

    def inv(self):
        return Poses(torch.linalg.inv(self.mat))

    def matrix(self):
        return self.mat


@pytest.mark.parametrize("fixed", [0, 1, 3])
def test_native_left_updates(fixed):
    from .revision_model import RevisionModel

    rng = np.random.default_rng(42)
    T = np.tile(np.eye(4), (5, 1, 1))
    T[:, :3, :3] = Rotation.random(5, random_state=rng).as_matrix()
    T[:, :3, 3] = rng.normal(size=(5, 3))

    def poses(A):
        return Poses(torch.as_tensor(A[None]))

    n = 5 - fixed
    model = RevisionModel.__new__(RevisionModel)
    model.slam = SimpleNamespace(tstamps_=torch.tensor([0, 1, 2, 4, 5]))
    model.short = ShortScale(np.eye(3), np.eye(4), None, None, 63.0)
    model.short.pairs = {i: (0.5, 2.0) for i in range(1, 6)}
    model.state = poses(T), None, None, fixed
    S = torch.zeros(1, n, n, 6, 6, dtype=torch.float64)
    y = torch.zeros(1, n, 1, 6, 1, dtype=torch.float64)
    H, b = model.short_system(S, y)
    assert (0.0, 0.0) in model.length_terms.obs
    assert torch.allclose(H, H.permute(0, 2, 1, 4, 3))
    v = rng.normal(size=(n, 6))

    def cost(h):
        change = np.tile(np.eye(4), (n, 1, 1))
        change[:, :3, 3] = v[:, :3] * h
        change[:, :3, :3] = Rotation.from_rotvec(v[:, 3:] * h).as_matrix()
        z = T.copy()
        z[fixed:] = change @ T[fixed:]
        return model.length_terms.evaluate(poses(z)).item()

    assert (cost(1e-6) - cost(-1e-6)) / 2.0e-6 == pytest.approx(
        -np.sum(b.numpy().reshape(n, 6) * v), abs=1.0e-7
    )
    model.short.pairs.clear()
    lhs, rhs = model.short_system(S, y)
    assert lhs is S and rhs is y and model.length_terms is None


def test_session_installs_at_start_and_no_depth_is_neutral():
    from .online_runtime import Session

    session = Session.__new__(Session)
    slam = SimpleNamespace()
    t = np.arange(0.0, 0.25, 0.005)
    session.short_input = (slam, np.eye(3), np.eye(4), t, np.zeros((len(t), 3)))
    session.pace = False
    session.stereo = SimpleNamespace(fb=63.0)
    session.stereo_prefetch = 1
    session.callback = SimpleNamespace(next=42)
    session.futures = []
    pool = SimpleNamespace(submit=lambda *args: None)
    with pytest.raises(ValueError):
        session.start([0.0, 0.12], None, pool)
    slam.joint_revision_model = SimpleNamespace()
    session.start([0.0, 0.12], None, pool)
    for k in range(2):
        session.prepare(k, (np.zeros((64, 64), np.uint8), np.zeros((64, 64)), None))
    stream = slam.joint_revision_model.short
    assert stream.measured == 1 and stream.usable == 0
    assert stream.pairs[1] == (0.0, 0.0)
