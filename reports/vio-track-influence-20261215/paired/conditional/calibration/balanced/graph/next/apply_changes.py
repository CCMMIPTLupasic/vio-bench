from pathlib import Path
src=Path('../tools/native_joint')
root=Path('../../../../../../../../vio-bench-m3ed-direction/tools/native_joint')
for name in ['streaming.py','run_online.py','joint_packet.py','ONLINE.md']:
    assert (src/name).read_bytes()==(root/name).read_bytes()
def update(name,edits):
 p=root/name
 s=p.read_text()
 for old,new in edits:
    assert s.count(old)==1,old
    s=s.replace(old,new)
 p.write_text(s)
update('streaming.py',[
 ('        self.count = 0','        self.count = 0\n        self.turn = None'),
 ('                self.anchor = self.anchor * heading','''                if self.turn is not None:
                    heading = self.turn.correct(self.anchor, heading, self.up, self.T[:3, 2])
                self.anchor = self.anchor * heading'''),
 ('        bias = self._observe(native, image) if valid else None','''        if valid and self.turn is not None:
            self.turn.observe(native, self.raw)
        bias = self._observe(native, image) if valid else None'''),
 ('        if bias is not None:\n            self.old_bias','''        if bias is not None:
            if self.turn is not None:
                self.turn.update()
            self.old_bias'''),
 ('    gyro_tilt: bool = False','    gyro_tilt: bool = False\n    turn_gain: bool = False\n    ray_power: float = 0.'),
 ('        self.tilt = TiltStream','''        if tuning.turn_gain:
            from .turn_gain import TurnGain
            self.course.turn = TurnGain(T[:3, :3])
        self.tilt = TiltStream'''),
 ('preferred_tracks=tuning.preferred_tracks)','preferred_tracks=tuning.preferred_tracks,\n                                          ray_power=tuning.ray_power)')])
update('run_online.py',[
 ('PROFILES["balanced-tilt"] = PROFILES["balanced"].copy()','PROFILES["balanced-tilt"] = PROFILES["balanced"].copy()\nPROFILES["balanced-turn"] = PROFILES["balanced"].copy()'),
 ('def stream_tuning(profile):','''def stream_tuning(profile):
    if profile == "balanced-turn":
        return dict(stream_tuning("balanced-tilt"), ray_power=1., turn_gain=True)'''),
 ('("balanced-horizon", "balanced-tilt")','("balanced-horizon", "balanced-tilt", "balanced-turn")')])
update('joint_packet.py',[
 ('    def __post_init__(self):','    ray_power: float = 0.     # relative precision based on off-axis distance\n\n    def __post_init__(self):'),
 ("optional = {'depth_rel', 'anchor_distance', 'preferred_tracks'}","optional = {'depth_rel', 'anchor_distance', 'preferred_tracks', 'ray_power'}"),
 ('def _solve(packet, gyro, rows, K, T, gain, start, noise):','''def _ray_weights(rows, K, power):
    """Symmetric weights at the two endpoints, normalized to preserve support."""
    f, center = np.diag(K)[:2], K[:2, 2]
    radius2 = .5 * sum(np.sum(((rows[:, i:i+2]-center)/f)**2, axis=1) for i in (2, 4))
    weights = (1.+radius2)**(-power)
    return weights/weights.mean()


def _weighted_median(values, weights):
    order = np.argsort(values)
    w = weights[order]
    return float(np.interp(.5*w.sum(), np.cumsum(w)-.5*w, values[order]))


def _solve(packet, gyro, rows, K, T, gain, start, noise, weights=None):'''),
 ('        ht = h.T * np.repeat(w, 2)','        if weights is not None:\n            w *= weights\n        ht = h.T * np.repeat(w, 2)'),
 ('''                gain = float(np.median(ratios[keep]))
                dx = _solve(packet, gyro, rows[keep], K, T, gain, start, noise)''','''                selected = rows[keep]
                weights = None
                if noise.ray_power:
                    weights = _ray_weights(selected, K, noise.ray_power)
                    gain = _weighted_median(ratios[keep], weights)
                else:
                    gain = float(np.median(ratios[keep]))
                dx = _solve(packet, gyro, selected, K, T, gain, start, noise, weights)''')])
