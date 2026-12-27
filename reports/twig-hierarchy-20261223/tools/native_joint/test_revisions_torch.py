import numpy as np
import pytest
import torch
from tools.native_joint.revisions import canonical_observations
from tools.native_joint.revisions_torch import (
    canonical_observations_torch,
    install_revision_buffer,
)


def test_vectorized_tensor_covariance_and_latest_rows_match_independent_reference():
    rng = np.random.default_rng(42)
    n = 500
    point = rng.integers(0, 20, n)
    source = point % 3
    target = rng.integers(3, 8, n)
    prediction = rng.integers(8, 20, n)
    xy = rng.normal(size=(n, 2)) * 20 + 300
    weight = np.repeat((rng.random(n) > 0.2)[:, None], 2, axis=1).astype(float)
    ref = canonical_observations(
        source, target, point, xy, weight, prediction, available_prediction=20
    )
    o = canonical_observations_torch(
        *[torch.as_tensor(x) for x in [source, target, point, xy, weight, prediction]],
        available_prediction=20,
    )
    assert np.array_equal(o.indices.numpy(), ref.indices)
    assert np.array_equal(o.revision_count.numpy(), ref.revision_count)
    assert np.array_equal(o.valid_revision_count.numpy(), ref.valid_revision_count)
    assert np.allclose(
        o.covariance_px2.numpy(), ref.covariance_px2, rtol=1e-12, atol=1e-12
    )


class FakeSLAM:
    def __init__(self):
        self.targets = torch.empty((1, 0, 2))
        self.weights = torch.empty((1, 0, 2))
        self.ii = torch.empty(0, dtype=torch.int64)
        self.jj = self.ii.clone()
        self.kk = self.ii.clone()
        self.n = 0
        self.frontend_prediction_frame = 0

    def predict_target(self):
        self.ii = torch.cat((self.ii, torch.tensor([0], dtype=torch.int64)))
        self.jj = torch.cat((self.jj, torch.tensor([1], dtype=torch.int64)))
        self.kk = torch.cat((self.kk, torch.tensor([3], dtype=torch.int64)))
        self.targets = torch.cat(
            (self.targets, torch.tensor([[[float(self.n), 2.0]]])), dim=1
        )
        self.weights = torch.cat((self.weights, torch.ones((1, 1, 2))), dim=1)

    def remove_factors(self, mask):
        self.ii = self.ii[~mask]
        self.jj = self.jj[~mask]
        self.kk = self.kk[~mask]
        self.targets = self.targets[:, ~mask]
        self.weights = self.weights[:, ~mask]


def test_native_lifecycle_keeps_data_weights_through_map_culling_and_factor_pruning():
    s = FakeSLAM()
    b = install_revision_buffer(s)
    for frame in [2, 4]:
        s.n = frame
        s.frontend_prediction_frame = frame
        s.predict_target()
        s.weights[:] = 0
    assert torch.all(b.raw_weights == 1)
    o = b.canonical()
    assert o.indices.tolist() == [1]
    assert b.summary["repeated_rows_removed"] == 1
    assert b.canonical() is o
    s.remove_factors(torch.tensor([True, False]))
    p = b.canonical()
    assert p.indices.tolist() == [0]
    assert b.prediction.tolist() == [4]
    assert p.revision_count.tolist() == [1]


def test_duplicate_install_and_misaligned_removal_are_errors():
    s = FakeSLAM()
    b = install_revision_buffer(s)
    with pytest.raises(ValueError):
        install_revision_buffer(s)
    with pytest.raises(ValueError):
        b.removing(torch.tensor([True]))


@pytest.mark.parametrize("floor", [float("nan"), float("inf"), 0.0, -1.0])
def test_invalid_pixel_floor_is_rejected(floor):
    ids = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(ValueError):
        canonical_observations_torch(
            ids,
            ids,
            ids,
            torch.zeros((1, 2)),
            torch.ones((1, 2)),
            ids,
            available_prediction=0,
            sigma_floor_px=floor,
        )


@pytest.mark.parametrize("available", [float("nan"), 1.5, -1])
def test_invalid_availability_is_rejected(available):
    ids = torch.tensor([0], dtype=torch.int64)
    with pytest.raises(ValueError):
        canonical_observations_torch(
            ids,
            ids,
            ids,
            torch.zeros((1, 2)),
            torch.ones((1, 2)),
            ids,
            available_prediction=available,
        )


@pytest.mark.parametrize(
    "dtype", [torch.float16, torch.int64, torch.float32, torch.float64]
)
def test_repeated_coordinates_have_finite_unit_floor_for_supported_real_dtypes(dtype):
    n = 200
    ids = torch.zeros(n, dtype=torch.int64)
    xy = torch.full((n, 2), 500, dtype=dtype)
    o = canonical_observations_torch(
        ids, ids, ids, xy, torch.ones((n, 2)), torch.arange(n), available_prediction=n
    )
    assert torch.isfinite(o.covariance_px2).all()
    assert torch.equal(o.covariance_px2[0], torch.eye(2, dtype=o.covariance_px2.dtype))


def test_empty_input_and_last_row_prediction_tie():
    ids = torch.empty(0, dtype=torch.int64)
    xy = torch.empty((0, 2))
    o = canonical_observations_torch(ids, ids, ids, xy, xy, ids, available_prediction=0)
    assert o.covariance_px2.shape == (0, 2, 2)
    ids = torch.zeros(3, dtype=torch.int64)
    o = canonical_observations_torch(
        ids,
        ids,
        ids,
        torch.arange(6.0).reshape(3, 2),
        torch.ones((3, 2)),
        torch.ones(3, dtype=torch.int64),
        available_prediction=1,
    )
    assert o.indices.tolist() == [2]


def test_cached_observations_keep_current_evaluation_provenance():
    s = FakeSLAM()
    b = install_revision_buffer(s)
    s.n = 2
    s.frontend_prediction_frame = 2
    s.predict_target()
    o = b.canonical()
    s.n = 3
    assert b.canonical() is o
    assert b.summary["available_prediction"] == 3


def test_native_float32_covariance_matches_reference_at_image_coordinate_scale():
    rng = np.random.default_rng(7)
    n = 1000
    point = rng.integers(0, 40, n)
    source = point % 3
    target = rng.integers(3, 8, n)
    pred = rng.integers(8, 20, n)
    xy = rng.uniform(0, 640, (n, 2)).astype(np.float32)
    w = np.ones_like(xy)
    ref = canonical_observations(
        source, target, point, xy, w, pred, available_prediction=20
    )
    o = canonical_observations_torch(
        *[torch.as_tensor(x) for x in [source, target, point, xy, w, pred]],
        available_prediction=20,
    )
    assert np.array_equal(o.indices.numpy(), ref.indices)
    assert np.allclose(
        o.covariance_px2.numpy(), ref.covariance_px2, rtol=1e-5, atol=1e-3
    )


def test_motion_memberships_select_latest_and_follow_pruning():
    slam = FakeSLAM()
    buffer = install_revision_buffer(
        slam, measure_packet=lambda s, start: (np.array([0.75 ** (start + 1)]), True, 12)
    )
    for k in (2, 4):
        slam.n = slam.frontend_prediction_frame = k
        slam.predict_target()
    assert buffer.motion[buffer.canonical().indices].tolist() == [0.75**2]
    slam.remove_factors(torch.tensor([False, True]))
    assert buffer.motion[buffer.canonical().indices].tolist() == [0.75]
