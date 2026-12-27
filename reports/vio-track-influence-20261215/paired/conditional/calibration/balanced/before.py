from pathlib import Path
src=Path('original')
root=Path('../../../../../../vio-bench-m3ed-direction/tools/native_joint')
for p in src.iterdir():assert (root/p.name).read_bytes()==p.read_bytes()
def update(name,edits):
 p=root/name
 s=p.read_text()
 for old,new in edits:
    assert s.count(old)==1,old
    s=s.replace(old,new)
 p.write_text(s)
update('streaming.py',[
 ('speed_mps=2., span_s=5.):','speed_mps=2., span_s=5., reference_tau_s=None):'),
 ('        self.span, self.speed = span_s, speed_mps','''        if reference_tau_s is not None and (not np.isfinite(reference_tau_s) or reference_tau_s <= 0):
            raise ValueError("Expected a positive vertical reference time constant")
        self.reference_tau_s = reference_tau_s
        self.span, self.speed = span_s, speed_mps'''),
 ('            self.pos = p.copy()','            self.reference_start = t\n            self.pos = p.copy()'),
 ('            self.up_sum += _unit(up)','''            # Decay the weight of later observations in the reference only.
            # The current local vertical continues to use a sliding window.
            w = (1. if self.reference_tau_s is None else
                 np.exp(-(t - self.reference_start) / self.reference_tau_s))
            self.up_sum += w * _unit(up)'''),
 ('    preferred_tracks: int = 0','    preferred_tracks: int = 0\n    reference_tau_s: float = None\n    propagate_scale: bool = False'),
 ('speed_mps=tuning.tilt_speed_mps)','speed_mps=tuning.tilt_speed_mps,\n                               reference_tau_s=tuning.reference_tau_s)')])
update('run_online.py',[
 ('def stream_tuning(profile):','''PROFILES["balanced-horizon"] = PROFILES["balanced"].copy()


def stream_tuning(profile):
    if profile == "balanced-horizon":
        return dict(stream_tuning("balanced"), reference_tau_s=15., propagate_scale=True)'''),
 ('    return settings\n','''    if profile == "balanced-horizon" and not settings["anchor_lag"]:
        raise ValueError("The horizon profile requires a lagged anchor")
    return settings
''')])
update('anchor_stream.py',[
 ('        self.time = -np.inf','        self.time = -np.inf\n        self.scale = None'),
 ('        self.time = original[0]', '''        if self.scale is not None:
            self.scale.update(original[0], original[1:4], corrected[1:4])
        self.time = original[0]'''),
 ('        return out\n','        return out if self.scale is None else self.scale.apply(out)\n')])
update('online_runtime.py',[('        slam.frontend_track_output = self.callback','''        if tuning.propagate_scale:
            from .horizon_scale import HorizonScale
            if cpu.anchor is None:
                raise ValueError("Scale propagation requires a lagged anchor")
            cpu.anchor.scale = HorizonScale()
        slam.frontend_track_output = self.callback''')])
(root/'horizon_scale.py').write_bytes(Path('correction.py').read_bytes())
