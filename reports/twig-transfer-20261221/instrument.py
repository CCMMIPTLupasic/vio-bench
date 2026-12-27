from pathlib import Path
src=Path('robust_turn.py').read_text()
def replace(old,new):
    global src
    assert old in src
    src=src.replace(old,new,1)
replace('*, rate_correction):','*, rate_correction, mode="normal"):\n        self.mode = mode\n        self.log = []\n        self.poses = []')
replace('r = Rotation.from_quat(pose[4:])','''r = Rotation.from_quat(pose[4:])
        self.poses.append(pose.copy())
        graph_yaw = klt_yaw = np.nan
        change = baseline = correction = gate = bounded = variance = precision_weight = 0.
        previous_angle = self.angle''')
replace('                beta =','''                    if self.mode in ('klt','solo','direct'):
                        change = klt_yaw
                beta =''')
replace('                    correction += gate * precision_weight * bounded','''                    if self.mode in ('nogate','solo'):
                        gate = 1.
                    if self.mode != 'prior':
                        correction += gate * precision_weight * bounded
                if self.mode == 'direct' and klt is not None:
                    correction = change / dt''')
replace('            self.pos +=','''            self.log.append(dict(t=t0,dt=dt,g=graph_yaw,v=klt_yaw,common=change,rate=self.rate,
                    smooth=self.diff,prior=baseline,motion=gate,precision=precision_weight,
                    bounded=bounded,extra=correction-baseline,added=self.angle-previous_angle,angle=self.angle))
            self.pos +=''')
Path('probe.py').write_text(src)
