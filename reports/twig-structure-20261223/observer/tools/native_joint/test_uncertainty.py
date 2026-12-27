import numpy as np
import pytest
from tools.native_joint.uncertainty import (
    conditional_whitener,
    joint_covariance,
    student_t,
)


def test_correlated_whitener_is_inverse_of_derived_full_covariance():
    C = np.array([[[4.0, 1.0], [1.0, 2.0]], [[1.0, 0.0], [0.0, 3.0]]])
    g = np.array([[0.03, -0.01], [0.0, 0.04]])
    p = np.array([400.0, 900.0])
    extra = np.array([0.0001, 0.0])
    W = conditional_whitener(C, g, p, extra)
    cov = joint_covariance(C, g, p, extra)
    assert np.allclose(
        np.einsum("nji,njk->nik", W, W), np.linalg.inv(cov), rtol=1e-12, atol=1e-12
    )
    assert np.all(np.linalg.eigvalsh(cov) > 0)


def test_sampling_pixel_error_changes_depth_covariance_and_cross_correlation():
    rng = np.random.default_rng(1)
    C = np.array([[[4.0, 1.0], [1.0, 2.0]]])
    g = np.array([[0.03, -0.02]])
    p = np.array([10000.0])
    noise = np.einsum(
        "ni,ji->nj", rng.standard_normal((100000, 2)), np.linalg.cholesky(C[0])
    )
    dr = np.einsum("ni,i->n", noise, g[0]) + rng.normal(0, 0.01, len(noise))
    samples = np.column_stack((noise, dr))
    expected = joint_covariance(C, g, p)[0]
    centered = samples - samples.mean(0)
    assert np.allclose(
        np.einsum("ni,nj->ij", centered, centered) / (len(samples) - 1),
        expected,
        rtol=0.05,
        atol=0.002,
    )


def test_correlated_depth_row_jacobian_matches_nonlinear_projection_difference():
    C = np.array([[[2.0, 0.3], [0.3, 1.0]]])
    g = np.array([[0.02, -0.01]])
    W = conditional_whitener(C, g, np.array([400.0]))[0]
    point = np.array([1.0, 0.5, 5.0])
    f = 246.0
    obs = np.array([53.0, 27.0, 0.21])

    def residual(t):
        x, y, z = point + t
        pred = np.array([f * x / z, f * y / z, 1 / z])
        return W @ (obs - pred)

    x, y, z = point
    J = np.array(
        [[f / z, 0, -f * x / z**2], [0, f / z, -f * y / z**2], [0, 0, -1 / z**2]]
    )
    numeric = np.column_stack(
        [
            (residual(np.eye(3)[i] * 1e-6) - residual(-np.eye(3)[i] * 1e-6)) / 2e-6
            for i in range(3)
        ]
    )
    assert np.allclose(numeric, -W @ J, rtol=1e-7, atol=1e-7)


def test_missing_depth_has_no_invented_depth_constraint():
    C = np.eye(2)[None]
    W = conditional_whitener(C, np.array([[np.nan, np.nan]]), np.array([0.0]))
    assert np.array_equal(W[0], np.diag([1.0, 1.0, 0.0]))
    with pytest.raises(ValueError):
        joint_covariance(C, np.zeros((1, 2)), np.array([0.0]))


def test_joint_student_t_suppresses_bad_depth_link_even_when_depth_residual_is_zero():
    _, w = student_t(np.array([[0.0, 0.0, 0.0], [40.0, 0.0, 0.0]]), np.array([3, 3]))
    assert w[1] < 0.005
    assert w[0] > 1


def test_student_t_irls_weight_is_actual_cost_gradient():
    r = np.array([[1.0, -2.0, 0.1]])
    cost, w = student_t(r, np.array([3]))
    eps = 1e-6
    for j in range(3):
        a = r.copy()
        a[0, j] += eps
        b = r.copy()
        b[0, j] -= eps
        numeric = (student_t(a, np.array([3]))[0] - student_t(b, np.array([3]))[0]) / (
            2 * eps
        )
        assert np.allclose(numeric, w * r[:, j], rtol=1e-8, atol=1e-8)


def test_invalid_covariance_and_noiseless_depth_are_rejected():
    with pytest.raises(ValueError):
        conditional_whitener(
            np.array([[[1.0, 2.0], [0.0, 1.0]]]), np.zeros((1, 2)), np.ones(1)
        )
    with pytest.raises(np.linalg.LinAlgError):
        conditional_whitener(np.zeros((1, 2, 2)), np.zeros((1, 2)), np.ones(1))
    with pytest.raises(ValueError):
        conditional_whitener(
            np.eye(2)[None], np.zeros((1, 2)), np.array([float("inf")])
        )


def test_local_depth_gradient_is_exact_for_a_linear_inverse_depth_field():
    from tools.native_joint.uncertainty import local_depth_geometry

    yy, xx = np.mgrid[:20, :30]
    rho = 0.1 + 0.001 * xx + 0.002 * yy
    p = np.full_like(rho, 10000.0)
    C = np.tile(np.eye(2), (3, 1, 1))
    g, extra, unknown = local_depth_geometry(
        rho, p, np.array([[5.0, 6.0], [10.0, 10.0], [20.0, 15.0]]), C
    )
    assert np.allclose(g, [[0.001, 0.002]] * 3, atol=1e-14)
    assert np.max(extra) < 1e-25
    assert not unknown.any()


def test_missing_depth_neighbours_increase_variance_and_do_not_create_values():
    from tools.native_joint.uncertainty import local_depth_geometry

    rho = np.zeros((5, 5))
    p = np.zeros_like(rho)
    rho[2, 2] = 0.2
    p[2, 2] = 10000
    g, extra, unknown = local_depth_geometry(
        rho, p, np.array([[2.0, 2.0], [0.0, 0.0]]), np.tile(np.eye(2), (2, 1, 1))
    )
    assert np.array_equal(g, np.zeros((2, 2)))
    assert unknown[0].all() and extra[0] > 0
    assert not unknown[1].any() and extra[1] == 0


def test_half_pixel_geometry_quantizes_center_once_before_unit_stencil():
    from tools.native_joint.uncertainty import local_depth_geometry

    yy, xx = np.mgrid[:5, :8]
    rho = 0.1 + 0.01 * xx
    p = np.full_like(rho, 1e6)
    g, extra, unknown = local_depth_geometry(
        rho, p, np.array([[2.5, 2.0], [0.5, 2.0]]), np.tile(np.eye(2), (2, 1, 1))
    )
    assert np.allclose(g, [[0.01, 0], [0.01, 0]])
    assert np.max(extra) < 1e-25
    assert not unknown.any()
