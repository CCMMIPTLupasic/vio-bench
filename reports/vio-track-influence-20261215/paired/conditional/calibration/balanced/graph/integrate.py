from pathlib import Path
src=Path('graph/before')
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
 ('    propagate_scale: bool = False','    propagate_scale: bool = False\n    gyro_tilt: bool = False'),
 ('        self.joint = None','''        self.gyro_tilt = None
        if tuning.gyro_tilt:
            from .gyro_tilt import GyroTilt
            self.gyro_tilt = GyroTilt(speed_mps=tuning.tilt_speed_mps)
        self.joint = None'''),
 ('    def push(self, native, projected, image, observe):','''    def _publish(self, row, gyro, covered):
        if self.gyro_tilt is not None:
            row = self.gyro_tilt.advance(row, gyro, covered, self.tilt.impulse)
        return self.tilt.advance(row)

    def push(self, native, projected, image, observe):'''),
 ('return [self.tilt.advance(pose)]','return [self._publish(pose, self.queue[0][1], covered)]'),
 ('return [self.tilt.advance(row) for row in rows]','return [self._publish(row, g, ok) for row, g, ok in zip(rows, gyros[1:], covered[1:])]'),
 ('return [self.tilt.advance(last)]','return [self._publish(last, self.queue[1][1], self.queue[1][2])]')])
update('run_online.py',[
 ('PROFILES["balanced-horizon"] = PROFILES["balanced"].copy()','''PROFILES["balanced-horizon"] = PROFILES["balanced"].copy()
PROFILES["balanced-tilt"] = PROFILES["balanced"].copy()'''),
 ('def stream_tuning(profile):','''def stream_tuning(profile):
    if profile == "balanced-tilt":
        return dict(stream_tuning("balanced-horizon"), gyro_tilt=True)'''),
 ('if profile == "balanced-horizon" and not settings["anchor_lag"]:','if profile in ("balanced-horizon", "balanced-tilt") and not settings["anchor_lag"]:')])
