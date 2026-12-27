import json
import sys
import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from . import joint_packet as jp
from .disparity_bias import DisparityBias, _linearize
from .test_packet_scale import K, observations, trajectory
from .run_online import main


def make_joint(p):
    return jp.JointStepper(K, np.eye(4), jp.PacketNoise(ray_power=1.), p[0],
                           keep_covariance=True)


@pytest.mark.parametrize('bias', [-.5, .5])
def test_signed_bias_is_causal_and_inputs_are_immutable(bias):
    p = trajectory(21)
    raw, test, shadow = [make_joint(p) for _ in range(3)]
    observer = DisparityBias(64., 640, 'observe')
    calibration = DisparityBias(64., 640, 'apply')
    for i in range(0, 20, 2):
        poses = p[i:i+3]
        rows = observations(poses, np.eye(4), 1.2)
        rows[:, 6] += (bias + .2*(rows[:, 2]-320)/500) / 64
        rows.flags.writeable = False
        args = poses, Rotation.identity(3), rows
        ref = raw.step(*args)[0]
        np.testing.assert_array_equal(observer.step(shadow, *args)[0], ref)
        out = calibration.step(test, *args)[0]
        if i == 0:
            np.testing.assert_array_equal(out, ref)
    assert observer.applied == 0 and calibration.applied == 9
    assert calibration.theta[0] == pytest.approx(bias, abs=.08)
    assert calibration.theta[1] > 0
    assert not np.allclose(out, ref)
    json.dumps(calibration.summary(K), allow_nan=False)


def test_disparity_and_motion_jacobians_for_both_directions():
    p = trajectory(3)
    p[:, 4:] = Rotation.from_euler('y', [0., .02, .05]).as_quat()
    T = np.eye(4)
    T[:3, 3] = [.4, .11, .7]
    rows = observations(p, T, 1.2)
    _, H = _linearize(p, rows, K, T, 1.2, 64., np.zeros(3))
    for j in range(8):
        def residual(eps):
            tr, z = p.copy(), rows.copy()
            if j < 6:
                tr[1+j//3:, 1+j%3] += eps/1.2
            else:
                z[:, 6] -= eps/64. * (1. if j == 6 else (z[:, 2]-320)/500)
            return jp._vision(tr, z, K, T, 1.2)[0]
        derivative = (residual(.0001)-residual(-.0001))/.0002
        np.testing.assert_allclose(derivative, H[:, :, 9+j], atol=1.e-7)


def test_zero_crossing_and_noncentered_principal_point():
    cal = DisparityBias(64., 640, 'apply')
    cal.theta[:] = [.2, 1.]
    assert cal.common(K) == 0.
    k = K.copy()
    k[0, 2] = 50.
    assert cal.common(k) == pytest.approx(.2 - 50.5/500)
    p = trajectory(3)
    cal.step(make_joint(p), p, Rotation.identity(3), None)
    assert cal.updates == 0


@pytest.mark.parametrize('args', [[], ['--right', 'camera1', '--profile', 'fast']])
def test_online_cli_requires_observer_stereo(monkeypatch, capsys, args):
    argv = ['run_online', '--entry', 'e', '--gyro-config', 'g', '--measurement-config',
            'm', '--out', 'unused-trajectory', '--disparity-bias', 'observe', *args, '--']
    monkeypatch.setattr(sys, 'argv', argv)
    with pytest.raises(SystemExit):
        main()
    assert '--disparity-bias requires' in capsys.readouterr().err
