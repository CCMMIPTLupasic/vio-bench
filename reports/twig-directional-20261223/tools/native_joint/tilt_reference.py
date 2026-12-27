"""Causal, optional tilt correction for the released stereo/gyro trajectory.

The accelerometer reports specific force in body axes, in m/s². No gravity
vector, mounting direction, ground-truth orientation or standstill is required.
This is a post-graph estimate with a fixed, empirically chosen speed response.
"""
import numpy as np
from scipy.spatial.transform import Rotation


def _norm(x):
    return np.linalg.norm(x, axis=1, keepdims=True)


def _unit(x):
    return x / np.maximum(_norm(x), 1.e-10)


def _impulse(poses, stamps, force):
    """Zero-order force hold, rotated at IMU times between available body poses."""
    t = poses[:, 0]
    r = Rotation.from_quat(poses[:, 4:])
    first = max(0, stamps.searchsorted(t[0], side="right")-1)
    last = stamps.searchsorted(t[-1], side="right")
    s = stamps[first:last]
    if not len(s) or s[0] > t[0]+.5 or t[-1]-s[-1] > .05 or np.any(np.diff(s) > .05):
        raise ValueError("Insufficient accelerometer coverage")
    left = np.clip(t.searchsorted(s, side="right")-1, 0, len(t)-2)
    a = np.clip((s-t[left]) / (t[left+1]-t[left]), 0, 1)
    dr = (r[:-1].inv()*r[1:]).as_rotvec()
    at_sample = r[left]*Rotation.from_rotvec(dr[left]*a[:, None])
    world = at_sample.apply(force[first:last])
    dt = np.diff(np.r_[s, t[-1]])
    integral = np.vstack([np.zeros(3), np.cumsum(world*dt[:, None], axis=0)])
    k = np.maximum(0, s.searchsorted(t, side="right")-1)
    return integral[k] + np.maximum(0, t-s[k])[:, None]*world[k]


def correct_tilt(poses, stamps, force, *, speed_mps, span_s=5.):
    """Return adjusted TUM poses and [elapsed, speed, weight, angle] diagnostics.

    The change in visual velocity removes translational acceleration from the
    integrated specific force. Compare the resulting up direction with its
    running mean. A bounded left rotation acts on each step without rescaling
    it. Nothing is fed back to the gyro bias estimator or earlier poses.
    """
    poses, stamps, force = (np.asarray(x, dtype=float) for x in (poses, stamps, force))
    if (poses.ndim != 2 or poses.shape[1] != 8 or len(poses) < 2 or
            stamps.ndim != 1 or len(stamps) < 2 or force.shape != (len(stamps), 3) or
            not all(np.isfinite(x).all() for x in (poses, stamps, force, speed_mps, span_s)) or
            speed_mps <= 0 or span_s < 1. or np.any(np.diff(poses[:, 0]) <= 0) or
            np.any(np.diff(stamps) <= 0)):
        raise ValueError("Expected finite ordered poses, IMU and positive speed with span >= 1 s")
    t, pos = poses[:, 0], poses[:, 1:4]
    impulse = _impulse(poses, stamps, force)
    # Half-second chord velocity represents the centre of its interval.
    b = np.maximum(0, np.minimum(np.arange(len(t))-1, t.searchsorted(t-.5)))
    velocity = (pos-pos[b]) / np.maximum(.001, t-t[b])[:, None]
    corrected = (impulse+impulse[b])*.5 - velocity
    i = t.searchsorted(t-span_s)
    duration = t-t[i]
    integrated_up = corrected-corrected[i]
    magnitude = _norm(integrated_up)[:, 0] / np.maximum(.001, duration)
    valid = ((duration >= span_s-.3) & (b[i] > 0) & (t[b[i]] >= stamps[0])
             & (magnitude > 6.) & (magnitude < 14.))
    up = _unit(integrated_up)
    reference = _unit(np.cumsum(up*valid[:, None], axis=0))
    rotation = np.cross(up, reference)
    rotation *= np.minimum(.05/np.maximum(_norm(rotation), 1.e-9), 1.)
    steps = np.diff(pos, axis=0)
    travel = np.r_[0., np.cumsum(_norm(steps)[:, 0])]
    speed = (travel-travel[i]) / np.maximum(.001, duration)
    weight = valid.astype(float) / (1. + (speed/speed_mps)**4)
    rotation *= weight[:, None]
    out = poses.copy()
    mid = Rotation.from_rotvec(.5*(rotation[1:]+rotation[:-1]))
    out[1:, 1:4] = pos[0] + np.cumsum(mid.apply(steps), axis=0)
    out[:, 4:] = (Rotation.from_rotvec(rotation)*Rotation.from_quat(poses[:, 4:])).as_quat()
    if not valid.any():
        out = poses.copy()
    else:
        out[:np.argmax(valid)] = poses[:np.argmax(valid)]
    return out, np.column_stack([t-t[0], speed, weight, _norm(rotation)])
