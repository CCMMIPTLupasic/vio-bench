"""One fixed-lag update of two body steps, using stereo tracks and gyro increments.

The input orientation is the motion-calibrated heading with visual tilt. Corrections
are small left increments in world axes. The local bias innovation is marginalized
at the end of each packet and never fed back into the long-term calibration.
"""
from dataclasses import dataclass
from typing import Optional
import numpy as np
from scipy.spatial.transform import Rotation

from .packet_scale import bridge, measure


@dataclass(frozen=True)
class PacketNoise:
    angle: float = .002       # rad, orientation anchor
    gyro: float = .0015       # rad per camera interval
    bias: float = .002        # rad/s, residual after motion calibration
    pixel: float = .7
    max_tracks: int = 32      # cap information, keep all observations
    parallax: float = 10.
    end_weight: float = 1.   # precision multiplier for the last orientation
    anchor_distance: float = 0.  # metres of prior travel, zero disables centring
    depth_rel: float = 0.    # relative stereo uncertainty along image motion
    min_tracks: int = 10     # accepted directed matches across both steps
    cross_track_px: float = 1.  # max residual perpendicular to projected displacement
    camera_y_angle: Optional[float] = None  # anchor SD around local camera Y, radians
    preferred_tracks: int = 0  # 0 disables adaptive parallax selection

    ray_power: float = 0.     # relative precision based on off-axis distance

    def __post_init__(self):
        if type(self.min_tracks) is not int or self.min_tracks < 1:
            raise ValueError("min_tracks must be a positive integer")
        if type(self.preferred_tracks) is not int or (self.preferred_tracks and
                                                     self.preferred_tracks < self.min_tracks):
            raise ValueError("preferred_tracks must be zero or at least min_tracks")
        optional = {'depth_rel', 'anchor_distance', 'preferred_tracks', 'ray_power'}
        if not all(np.isfinite(v) and (v >= 0 if k in optional else v > 0)
                   for k, v in vars(self).items() if not (k == "camera_y_angle" and v is None)):
            raise ValueError("Noise and support parameters must be finite and positive")


def _support(ratios, px, epi, noise):
    keep = ((ratios > .3) & (ratios < 3) & (epi < noise.cross_track_px)
            & (px > noise.parallax))
    count = int(keep.sum())
    if noise.preferred_tracks and count > noise.preferred_tracks:
        # A given pixel error affects scale less at large parallax. Tighten
        # the floor only with spare observations. Preserve ties and all
        # otherwise valid matches with at least 20 px of parallax.
        index = count - noise.preferred_tracks
        floor = min(20., np.partition(px[keep], index)[index])
        keep &= px >= floor
        count = int(keep.sum())
    return keep, count


def _cross(a):
    x, y, z = a.T
    zero = np.zeros_like(x)
    return np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=1).reshape(-1, 3, 3)


def _vision(packet, rows, K, T, gain):
    """Residual and Jacobian w.r.t. step rotation differences and metric gain."""
    rot = Rotation.from_quat(packet[:, 4:])
    cam = rot.as_matrix() @ T[:3, :3]
    arm = rot.apply(T[:3, 3])
    pos = packet[:, 1:4]
    i, j = rows[:, 0].astype(int), rows[:, 1].astype(int)
    f, center = np.diag(K)[:2], K[:2, 2]
    rays = np.column_stack([(rows[:, 2:4]-center)/f, np.ones(len(rows))])
    src = np.einsum('nij,nj->ni', cam[i], rays)
    target = (rows[:, 4:6]-center)/f
    D = (cam[j, :, :2] - cam[j, :, 2:] * target[:, None, :])*f
    D = D.transpose(0, 2, 1)
    rho = rows[:, 6:7]
    ray = src + rho*arm[i]
    step = rho*(pos[i]-pos[j])
    r = np.einsum('nij,nj->ni', D, ray + gain*step - rho*arm[j])
    # Step direction follows the mean of its endpoint corrections. A common
    # rotation of the whole triplet must leave the image residual unchanged.
    J = D @ _cross(ray + .5*gain*step)
    J *= (j-i)[:, None, None]
    A = np.einsum('nij,nj->ni', D, step)
    return r, J, A, np.minimum(i, j)


def _ray_weights(rows, K, power):
    """Symmetric weights at the two endpoints, normalized to preserve support."""
    f, center = np.diag(K)[:2], K[:2, 2]
    radius2 = .5 * sum(np.sum(((rows[:, i:i+2]-center)/f)**2, axis=1) for i in (2, 4))
    weights = (1.+radius2)**(-power)
    return weights/weights.mean()


def _weighted_median(values, weights):
    order = np.argsort(values)
    w = weights[order]
    return float(np.interp(.5*w.sum(), np.cumsum(w)-.5*w, values[order]))


def _solve(packet, gyro, rows, K, T, gain, start, noise, weights=None, *, track_scales=None, normal_out=None, model=None):
    """Robust linearized MAP in [dtheta1, dtheta2, residual body bias, dgain]."""
    r, J, A, edge = _vision(packet, rows, K, T, gain)
    n = len(rows)
    H = np.zeros((n, 2, 10))
    H[:, :, :3] = J*(1-2*edge)[:, None, None]
    H[:, :, 3:6] = J*edge[:, None, None]
    H[:, :, 9] = A
    r = r - (J @ start)*(edge == 0)[:, None]
    R = Rotation.from_quat(packet[:, 4:])
    dt = np.diff(packet[:, 0])
    dg = gyro[:-1].inv()*gyro[1:]
    innov = (R[:-1]*dg*R[1:].inv()).as_rotvec()
    innov[0] += start
    G = np.zeros((2, 3, 10))
    G[0, :, :3] = np.eye(3)
    G[1, :, :3] = -np.eye(3)
    G[1, :, 3:6] = np.eye(3)
    G[:, :, 6:9] = R[:-1].as_matrix()*dt[:, None, None]
    G = G.reshape(-1, 10)/noise.gyro
    prior = G.T @ G + np.diag([noise.angle**-2]*6 + [noise.bias**-2]*3 + [0.])
    rhs = G.T @ (innov.ravel()/noise.gyro)
    prior[3:6, 3:6] += np.eye(3)*(noise.end_weight-1)/noise.angle**2
    if noise.camera_y_angle is not None and noise.camera_y_angle != noise.angle:
        # The unknown increments are in world axes. Only replace precision along
        # the physical camera Y at each pose, including the end-anchor multiplier.
        directions = R[1:].apply(T[:3, 1])
        diff = noise.camera_y_angle**-2 - noise.angle**-2
        for i, weight in enumerate((1., noise.end_weight)):
            block = slice(3*i, 3*i+3)
            prior[block, block] += weight*diff*np.outer(directions[i], directions[i])
    if noise.depth_rel or track_scales is not None:
        # Whiten along the image displacement caused by inverse depth.
        # For nonzero camera lever arm the full translation matters.
        i, j = rows[:, 0].astype(int), rows[:, 1].astype(int)
        arm = R.apply(T[:3, 3])
        center = packet[:, 1:4]*gain+arm
        delta = (center[i]-center[j])*rows[:, 6:7]
        cam = R.as_matrix() @ T[:3, :3]
        ray = np.einsum('nji,nj->ni', cam[j], delta)
        par = ray[:, :2]*np.diag(K)[:2] - ray[:, 2:]*(rows[:, 4:6]-K[:2, 2])
        norm = np.linalg.norm(par, axis=1)
        unit = par/np.maximum(norm[:, None], 1.e-10)
        shrink = 1-1/np.sqrt(1+(noise.depth_rel*norm/noise.pixel)**2)
        W = np.eye(2)-shrink[:, None, None]*unit[:, :, None]*unit[:, None, :]
        if track_scales is not None:
            from whitening import whitener
            W = whitener(track_scales, par) @ W
        H = W @ H
        r = (W @ r[:, :, None])[:, :, 0]
    if model is not None:
        r, H, prior, rhs = model.augment(packet, rows, K, T, gain, noise, r, H, prior, rhs)
    h = H.reshape(-1, H.shape[-1])
    x = np.zeros(h.shape[1])
    for _ in range(5):
        e = r + H @ x
        w = min(1., noise.max_tracks/n) / (noise.pixel**2 + (e*e).sum(1))
        if weights is not None:
            w *= weights
        ht = h.T * np.repeat(w, 2)
        normal = prior + np.einsum('ik,kj->ij', ht, h)
        x = np.linalg.solve(normal, rhs - np.einsum('ik,k->i', ht, r.ravel()))
    if normal_out is not None:
        if model is None:
            normal_out[:] = normal
        else:
            model.marginalize(x, normal, normal_out)
            x = x[:10]
    return x


class JointStepper:
    """Carry the scale prior and left rotation between consecutive triplets."""

    def __init__(self, K, T, noise, first, *, keep_covariance=False):
        self.normal = np.empty((10, 10)) if keep_covariance else None
        self.covariance = None
        self.K, self.T, self.noise = K, T, noise
        self.model = None
        self.scores = np.zeros(2)
        self.start = np.zeros(3)
        self.offset = 0.
        self.distance = noise.anchor_distance
        self.position = first[1:4].copy()
        self.stamp = first[0]

    def step(self, packet, gyro, rows):
        if (packet.shape != (3, 8) or packet[0, 0] != self.stamp or
                not np.all(np.diff(packet[:, 0]) > 0) or not np.isfinite(packet).all()):
            raise ValueError("Packets must share exactly one endpoint")
        K, T, noise = self.K, self.T, self.noise
        scores, start = self.scores, self.start
        offset, distance = self.offset, self.distance
        out = packet[1:].copy()
        self.covariance = None
        use_bridge = False
        count, gain = 0, 1.
        x = np.zeros(10)
        if rows is not None and len(rows):
            if self.model is not None:
                rows = self.model.predict(rows, K)
            alt = bridge(packet, gyro)
            use_bridge = bool(scores[1] < scores[0])
            results = [measure(p, rows, K, T) for p in (packet, alt)]
            scores += [result[0] for result in results]
            packet = alt if use_bridge else packet
            _, ratios, px, epi = results[int(use_bridge)]
            keep, count = _support(ratios, px, epi, noise)
            if count >= noise.min_tracks:
                if hasattr(self, 'rank_fb'):
                    from .rank_support import rank_support
                    keep=rank_support(ratios,px,epi,noise,rows,self.rank_fb,count)
                if hasattr(self, "diagnostic"):
                    rows = self.diagnostic(packet,rows,keep)
                    _, ratios, _, _ = measure(packet,rows,K,T)
                selected = rows[keep]
                weights = None
                if noise.ray_power:
                    weights = _ray_weights(selected, K, noise.ray_power)
                    median_weights = weights
                    if getattr(self,"neighbor_weight",None) is not None and self.neighbor_weight.ndim==1:
                        alternative = weights*self.neighbor_weight[keep]
                        alternative /= alternative.mean()
                        path = getattr(self,'neighbor_path','both')
                        if path in ('median','both'):
                            median_weights = alternative
                        if path in ('solver','both'):
                            weights = alternative
                    gain = _weighted_median(ratios[keep], median_weights)
                else:
                    gain = float(np.median(ratios[keep]))
                if getattr(self,"use_all",False):
                    selected=rows
                    weights=_ray_weights(rows,K,noise.ray_power)
                scales = getattr(self, "neighbor_weight", None)
                if scales is not None:
                    scales = scales[keep] if scales.ndim==2 else None
                if scales is not None and scales.shape[1]>2:
                    from whitening import shift_target
                    selected=shift_target(packet,selected,K,T,gain,scales[:,2:4],scales[0,4]>0)
                    scales=scales[:,:2] if scales[0,5]>0 else None
                dx = _solve(packet, gyro, selected, K, T, gain, start, noise, weights, track_scales=scales,
                            normal_out=self.normal, model=self.model)
                if (.3 < gain+dx[9] < 3 and np.linalg.norm(dx[:6]) <= .03
                        and np.isfinite(dx).all()):
                    if self.model is not None:
                        self.model.accept()
                    x = dx
                    gain += x[9]
                    if self.normal is not None:
                        self.covariance = np.linalg.inv(self.normal)
        d = np.vstack([start, x[:3], x[3:6]])
        step = np.diff(packet[:, 1:4], axis=0)
        if noise.anchor_distance and count >= noise.min_tracks:
            # Remove only the systematic part of the local
            # change from the stereo median. Never use the current gain to
            # estimate its own drift. No IMU-to-camera lever arm is rescaled.
            median = gain-x[9]
            length = median*np.linalg.norm(step, axis=1).sum()
            drift = offset/distance
            offset += length*np.clip(np.log(gain/median), -.04, .04)
            distance += length
            gain *= np.exp(-drift)
        step = Rotation.from_rotvec(.5*(d[:-1]+d[1:])).apply(step)*gain
        out[:, 1:4] = self.position + np.cumsum(step, axis=0)
        out[:, 4:] = (Rotation.from_rotvec(d[1:]) *
                              Rotation.from_quat(packet[1:, 4:])).as_quat()
        self.start = d[2]
        self.position = out[-1, 1:4].copy()
        self.stamp = out[-1, 0]
        self.offset, self.distance = offset, distance
        return out, (use_bridge, gain, count, np.linalg.norm(x[:6]),
                     np.linalg.norm(x[6:9]), x[9])


def refine_joint(poses, ids, gyro, covered, observe, K, T, noise=PacketNoise()):
    """Fuse course, tilt, a local bias innovation and scale once per triplet."""
    if (poses.ndim != 2 or poses.shape[1] != 8 or not np.isfinite(poses).all()
            or np.any(np.diff(poses[:, 0]) <= 0) or not np.all(np.diff(ids) > 0)
            or not len(gyro) == len(ids) == len(poses) == len(covered)):
        raise ValueError("Expected matched, ordered poses, frames and rotations")
    out = poses.copy()
    history = []
    if not len(poses):
        return out, history
    state = JointStepper(K, T, noise, poses[0])
    for k in range(0, len(poses)-2, 2):
        section = slice(k, k+3)
        valid = ids[k+2]-ids[k] == 2 and np.all(covered[section])
        out[k+1:k+3], stats = state.step(poses[section], gyro[section],
                                        observe(k) if valid else None)
        history.append((k+2, *stats))
    if len(poses) and len(poses) % 2 == 0:
        out[-1, 1:4] += out[-2, 1:4] - poses[-2, 1:4]
    return out, history
