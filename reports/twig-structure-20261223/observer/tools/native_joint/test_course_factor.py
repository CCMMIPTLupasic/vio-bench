import numpy as np
from scipy.spatial.transform import Rotation

from .course_factor import CourseFactor, heading_error


def test_heading_jacobian_matches_camera_left_update():
    R = Rotation.from_rotvec([[.08, .11, -.1], [-.03, .15, .12]]).as_matrix()
    up = np.array([0., -1., 0.])
    target = np.tile([0., 0., 1.], (2, 1))
    value, J = heading_error(R, target, up)
    for i, j in np.ndindex(J.shape):
        d = np.zeros_like(J)
        d[i, j] = 1e-7
        r = R @ Rotation.from_rotvec(-d).as_matrix()
        numeric = (heading_error(r, target, up)[0] - value) / 1e-7
        np.testing.assert_allclose(J[i, j], numeric, atol=1e-7)


def test_course_curvature_and_prior_only_after_activation(tmp_path):
    p = tmp_path/"course.npz"
    np.savez(p, times=[2., 4.], bias=[[.1, 0., 0.], [.2, 0., 0.]], clock=[2., 3., 4.],
             forward=np.tile([0., 0., 1.], (3, 1)), up=[0., -1., 0.], sigma=.01, strength=.05)
    factor = CourseFactor(p)
    assert factor.prior(1.9, None, 100.) == (None, 100.)
    np.testing.assert_allclose(factor.prior(3., None, 100.)[0], [.1, 0., 0.])
    H = np.eye(15)
    rhs = np.zeros(15)
    T = np.tile(np.eye(4), (3, 1, 1))
    T[:, :3, :3] = Rotation.from_rotvec([0., .05, 0.]).as_matrix()
    cost = factor.add(H, rhs, np.eye(12), np.array([0., 1., 2.]), T, 1)
    assert np.count_nonzero(rhs) == 1
    dx = np.linalg.solve(H, rhs)[:12]
    assert cost(1., dx) < cost(0., dx)
    np.testing.assert_allclose((cost(1e-6, dx)-cost(0., dx))/1e-6, -dx@rhs[:12], atol=1e-9)


def test_reference_keeps_all_camera_times_after_activation(tmp_path):
    from .course_factor import write_reference
    poses = np.zeros((3, 8))
    poses[:, 0] = [0., .2, .4]
    poses[:, 7] = 1.
    stamps = np.arange(41)*.01
    rates = np.tile([0., .01, 0.], (41, 1))
    path = tmp_path/"reference.npz"
    write_reference(path, poses, np.arange(5)*.1, stamps, rates,
                    [(1, np.array([0., .01, 0.]))], np.eye(4))
    factor = CourseFactor(path)
    np.testing.assert_allclose(factor.clock, [.2, .3, .4])
    np.testing.assert_allclose(factor.target, np.tile([0., 0., 1.], (3, 1)))


def test_retain_tilt_keeps_joint_yaw_and_local_steps():
    from .course_factor import retain_tilt
    a = np.zeros((3, 8))
    a[:, 0] = [0., .1, .2]
    a[:, 7] = 1.
    yaw = Rotation.from_euler("y", .3)
    b = a.copy()
    r = yaw*Rotation.from_euler("x", .2)
    b[:, 4:] = r.as_quat()
    b[:, 1:4] = np.arange(3)[:, None]*r.apply([0., 0., 1.])
    out = retain_tilt(a, b, 0, np.eye(4))
    np.testing.assert_allclose(out[:, 1:4], np.arange(3)[:, None]*yaw.apply([0., 0., 1.]), atol=1e-10)
    np.testing.assert_allclose(out[:, 4:], np.tile(yaw.as_quat(), (3, 1)), atol=1e-10)
