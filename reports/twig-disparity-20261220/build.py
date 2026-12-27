from data import *
from difflib import unified_diff
import shutil
folder=root/'candidate'
original=e.src/'tools/native_joint'
def updated(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)
def build():
    if not (folder/'tools').exists():shutil.copytree(e.src/'tools',folder/'tools',ignore=shutil.ignore_patterns('__pycache__'))
    dest=folder/'tools/native_joint'
    patch=''
    rel='tools/native_joint/'
    def write(name,s):
        nonlocal patch
        f=original/name
        old=f.read_text() if f.exists() else ''
        compile(s,name,'exec')
        (dest/name).write_text(s)
        patch+=''.join(unified_diff(old.splitlines(True),s.splitlines(True),fromfile='a/'+rel+name if old else '/dev/null',tofile='b/'+rel+name))
    st=(original/'streaming.py').read_text()
    st=updated(st,'        self.closed = False','''        self.closed = False
        self.stereo_scale = None

    def enable_stereo_scale(self, fb, applied_offset):
        """Opt in before the first frame, on a calibrated rectified stereo stream only."""
        from .stereo_scale import StereoScale
        if self.joint is not None or self.window is None or self.closed:
            raise RuntimeError("Enable before the first frame with the velocity window active")
        self.stereo_scale = StereoScale(fb, applied_offset)''')
    st=updated(st,'        rows, stats = self.joint.step', '''        if self.stereo_scale is not None:
            self.window.scale_mean = self.stereo_scale.update(
                points, [pose[0] for pose in poses], self.course.stamps,
                self.course.omega, self.T, self.K)
        rows, stats = self.joint.step''')
    write('streaming.py',st)
    w=(original/'velocity_window.py').read_text()
    w=updated(w,'    normal: np.ndarray','    normal: np.ndarray\n    scale_rhs: np.ndarray')
    w=updated(w,'def _node(t, q, gyro, velocity, force_mean, covariance, gain):','def _node(t, q, gyro, velocity, force_mean, covariance, gain, scale_mean=0.):')
    w=updated(w,'''    H[:4, :4] += np.linalg.inv(_prior(covariance, gain))
    return _Node(t, q, gyro, velocity, force_mean, H)''','''    precision = np.linalg.inv(_prior(covariance, gain))
    H[:4, :4] += precision
    # Mean of [rotation, fractional scale] is [0, 0, 0, scale_mean].
    return _Node(t, q, gyro, velocity, force_mean, H, precision[:, 3] * scale_mean)''')
    w=updated(w,'    U = U.reshape(7*n, 10)','    U[:, :4, 9] += np.stack([node.scale_rhs for node in nodes])\n    U = U.reshape(7*n, 10)')
    w=updated(w,'        self.gravity = GravityWindow','        self.scale_mean = 0.\n        self.gravity = GravityWindow')
    w=updated(w,' / dt, covariance, gain)',' / dt, covariance, gain, self.scale_mean)')
    write('velocity_window.py',w)
    solver=(cal/'metric_offset.py').read_text().split('class OnlineOffset')[0]
    rotation=(cal/'bias_tracks.py').read_text().split('def relative_rotation')[1].split('\n\ndef ')[0]
    mod=solver+'from scipy.spatial.transform import Rotation\n\ndef relative_rotation'+rotation+'\n'+'''class StereoScale:
    """One bounded fractional step correction per completed three-frame packet.

    fb is focal length in pixels times baseline in metres. applied_offset is
    the disparity offset already included in the observed inverse depths.
    This does not update the stereo calibration or change any tracks.
    """
    def __init__(self, fb, applied_offset):
        if not np.isfinite([fb, applied_offset]).all() or fb <= 0.:
            raise ValueError("Invalid stereo parameters")
        self.fb, self.reference = fb, applied_offset
        self.history = deque()
        self.last = -np.inf

    def update(self, rows, clock, stamps, rates, T, K):
        t = clock[2]
        if not (clock[0] < clock[1] < t and t > self.last):
            raise ValueError("Invalid packet time")
        if t - self.last >= 1.:
            self.history.clear()
        self.last = t
        while self.history and t - self.history[0][0] > 10.:
            self.history.popleft()
        if rows is None or not len(rows):
            return 0.
        votes = []
        for j in (0, 1):
            rot = relative_rotation(clock[j], clock[j+1], stamps, rates, T)
            if rot is None:
                continue
            for i, k, relative in ((j, j+1, rot), (j+1, j, rot.T)):
                obs = rows[(rows[:, 0] == i) & (rows[:, 1] == k)]
                raw = obs[:, 6].astype(float) * self.fb - self.reference
                fit = solve_pair(obs[:, 2:4], obs[:, 4:6], raw, K, relative)
                if fit is not None:
                    votes.append(fit[0])
        if votes:
            self.history.append((t, float(np.median(votes))))
        if len(self.history) < 4:
            return 0.
        delta = self.reference - np.median([v for _, v in self.history])
        # Heuristic response per pixel, with a 0.30 px dead band.
        return float(np.clip(np.sign(delta)*max(0., abs(delta)-.30)/8., -.10, .10))
'''
    write('stereo_scale.py',mod)
    (root/'stereo-scale.patch').write_text(patch)
if __name__=='__main__':build()
