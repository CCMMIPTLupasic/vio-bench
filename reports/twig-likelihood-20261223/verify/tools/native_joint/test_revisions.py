import numpy as np
import pytest
from tools.native_joint.revisions import canonical_observations, RawRevisionWeights


def observations(xy, prediction, point=None, target=None, weight=None, source=None):
    n = len(xy)
    return canonical_observations(
        np.zeros(n, dtype=int) if source is None else source,
        np.ones(n, dtype=int) if target is None else target,
        np.zeros(n, dtype=int) if point is None else point,
        np.asarray(xy, float),
        np.ones((n, 2)) if weight is None else weight,
        np.asarray(prediction, int),
        available_prediction=max(prediction, default=0),
    )


def test_unique_observations_preserve_order_and_unit_precision():
    o = observations([[4, 5], [2, 3]], [2, 2], point=np.array([9, 3]))
    assert np.array_equal(o.indices, [0, 1])
    assert np.array_equal(o.covariance_px2, np.tile(np.eye(2), (2, 1, 1)))


def test_newest_prediction_wins_even_with_reordered_input_and_lower_weight():
    o = observations(
        [[9, 9], [1, 1], [2, 2]],
        [7, 4, 6],
        weight=np.array([[0.1, 0.1], [1, 1], [1, 1]]),
    )
    assert o.indices.tolist() == [0]
    assert o.revision_count.tolist() == [3]


def test_invisible_newest_does_not_resurrect_stale_visible_result():
    o = observations([[1, 2], [0, 0]], [2, 4], weight=np.array([[1, 1], [0, 0]]))
    assert o.indices.tolist() == [1]
    assert o.valid_revision_count.tolist() == [1]
    assert np.array_equal(o.covariance_px2[0], np.eye(2))


def test_repeated_same_pixel_does_not_increase_precision():
    for n in [1, 20]:
        o = observations(np.tile([4, 8], (n, 1)), np.arange(2, n + 2))
        assert o.unique_rows == 1
        assert np.array_equal(o.covariance_px2[0], np.eye(2))


def test_dispersion_is_not_divided_by_correlated_network_call_count():
    a = observations([[0, 0], [4, 2]], [2, 3])
    b = observations([[0, 0], [4, 2], [0, 0], [4, 2]], [2, 3, 4, 5])
    assert b.covariance_px2[0, 0, 0] > 6
    assert a.covariance_px2[0, 0, 1] > 0
    assert np.linalg.eigvalsh(b.covariance_px2[0]).min() >= 1 - 1e-12


def test_distinct_frames_and_points_remain_distinct_measurements():
    o = observations(
        [[1, 1], [2, 2], [3, 3]],
        [4, 4, 4],
        point=np.array([1, 1, 2]),
        target=np.array([2, 3, 2]),
    )
    assert o.indices.tolist() == [0, 1, 2]


def test_newest_revisions_remove_artificial_weight_of_old_predictions():
    xy = np.r_[np.zeros((20, 2)), [[1, 1], [1, 1], [1, 1]]]
    point = np.r_[np.zeros(21, dtype=int), 1, 2]
    prediction = np.r_[np.arange(2, 22), 22, 22, 22]
    o = observations(xy, prediction, point=point)
    assert np.mean(xy[:, 0]) < 0.2
    assert np.mean(xy[o.indices, 0]) == 1


def test_future_or_changed_anchor_is_rejected():
    with pytest.raises(ValueError, match="unavailable"):
        canonical_observations(
            np.array([0]),
            np.array([3]),
            np.array([1]),
            np.array([[1.0, 2.0]]),
            np.ones((1, 2)),
            np.array([4]),
            available_prediction=3,
        )
    with pytest.raises(ValueError, match="anchor"):
        observations([[1, 2], [1, 2]], [2, 3], source=np.array([0, 1]))
    with pytest.raises(ValueError, match="anchor"):
        observations(
            [[1, 2], [1, 2]], [3, 3], source=np.array([0, 1]), target=np.array([1, 2])
        )


def test_buffer_removal_keeps_raw_visibility_separate_from_mutable_pose_gate():
    b = RawRevisionWeights()
    w = np.ones((2, 2))
    b.append(w, 4)
    w[:] = 0
    b.append(np.zeros((1, 2)), 6)
    b.remove(np.array([False, True, False]))
    assert np.array_equal(b.weights, [[1, 1], [0, 0]])
    assert b.prediction.tolist() == [4, 6]
    with pytest.raises(ValueError):
        b.remove(np.array([True]))
