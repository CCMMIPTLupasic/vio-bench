from pathlib import Path
src=Path('tools/native_joint')
def modify(file,edits):
 p=src/file;s=p.read_text()
 for k,v in edits:
    assert s.count(k)==1,(file,k)
    s=s.replace(k,v)
 p.write_text(s)
modify('run_online.py',[
 ('PROFILES["balanced-observer"] = PROFILES["balanced"].copy()', 'PROFILES["balanced-observer"] = PROFILES["balanced"].copy()\nPROFILES["balanced-continuity"] = PROFILES["balanced"].copy()'),
 ('def stream_tuning(profile):','def stream_tuning(profile):\n    if profile == "balanced-continuity":\n        return dict(stream_tuning("balanced-observer"), scale_continuity=True)')])
modify('velocity_window.py',[
 ('from dataclasses import dataclass','from dataclasses import dataclass\nfrom typing import Optional'),
 ('@dataclass\nclass _Node:', '''@dataclass(frozen=True)
class ScaleEvidence:
    """Two log scale estimates for one completed packet, before tilt updates."""

    gain_log: float
    reference: float

    @classmethod
    def measure(cls, gain, graph_length, corrected_length, covariance):
        if (covariance is None or graph_length <= .05 or gain <= 0.
                or not np.isfinite([gain, graph_length, corrected_length, covariance[9, 9]]).all()
                or covariance[9, 9] < 0.):
            return None
        x = float(np.clip(np.log(gain), -.25, .25))
        ratio = max(1.e-5, corrected_length) / graph_length
        y = float(np.clip(np.log(ratio), -.25, .25))
        return cls(x, .5 * (x + y))

    def constrain(self, previous, normal, rhs):
        """Add (s_next - s_prev + change in reference)^2 / variance."""
        weight = 1. / (.015**2 + (self.gain_log - previous.gain_log)**2)
        change = self.reference - previous.reference
        normal[3, 3] += weight
        normal[10, 10] += weight
        normal[3, 10] -= weight
        normal[10, 3] -= weight
        rhs[3] += weight * change
        rhs[10] -= weight * change


@dataclass
class _Node:'''),
 ('    normal: np.ndarray\n','    normal: np.ndarray\n    scale: Optional[ScaleEvidence] = None\n'),
 ('    return _mul(W, J), _mv(W, target)','''    normal, rhs = _mul(W, J), _mv(W, target)
    if left.scale is not None and right.scale is not None:
        right.scale.constrain(left.scale, normal, rhs)
    return normal, rhs'''),
 ('def _estimate(self, row, gain, covariance):','def _estimate(self, row, gain, covariance, evidence):'),
 ('        if self.nodes:\n            self.pairs','        node.scale = evidence\n        if self.nodes:\n            self.pairs'),
 ('covariance=None, *, flush=False):','covariance=None, *, evidence=None, flush=False):'),
 ('path = self._estimate(row, gain, covariance)','path = self._estimate(row, gain, covariance, evidence)')])
modify('streaming.py',[
 ('    tilt_observer: bool = False','    tilt_observer: bool = False\n    scale_continuity: bool = False'),
 ('        self.window = None','''        self.window = None
        self.scale_continuity = tuning.scale_continuity
        if self.scale_continuity and not tuning.velocity_window:
            raise ValueError("Scale continuity requires velocity window")'''),
 ('gain=1., *, flush=False):','gain=1., *, evidence=None, flush=False):'),
 ('self.joint.covariance, flush=flush)','self.joint.covariance,\n                                   evidence=evidence, flush=flush)'),
 ('                return self._window_row(pose, self.queue[0][1], covered)','''                if self.scale_continuity:
                    self.scale_origin = native[1:4].copy(), pose[1:4].copy()
                return self._window_row(pose, self.queue[0][1], covered)'''),
 ('            result = []\n            for row, g, ok in zip(rows, gyros[1:], covered[1:]):\n                result.extend(self._window_row(row, g, ok, stats[1]))','''            evidence = None
            if self.scale_continuity:
                from .velocity_window import ScaleEvidence
                graph, corrected = self.scale_origin
                evidence = ScaleEvidence.measure(
                    stats[1], np.linalg.norm(native[1:4] - graph),
                    np.linalg.norm(rows[-1, 1:4] - corrected), self.joint.covariance)
                self.scale_origin = native[1:4].copy(), rows[-1, 1:4].copy()
            result = []
            for row, g, ok in zip(rows, gyros[1:], covered[1:]):
                result.extend(self._window_row(row, g, ok, stats[1], evidence=evidence))''')])
