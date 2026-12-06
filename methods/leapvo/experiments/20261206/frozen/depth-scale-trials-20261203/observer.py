"""Passive dual emitter: retain pure visual and emit gyro-heading in the same loop."""
import numpy as np
from pure_visual_observer import Observer as PureObserver
from gyro_observer import Observer as GyroObserver
class Observer:
    def __init__(self,case,start_time,out):
        self.visual=PureObserver(case,start_time,out)
        self.gyro=GyroObserver(case,start_time,out.parent/'gyro_online')
        self.gyro_out=out.parent/'gyro_online'
    def observe(self,frame,t,camera_pair,frame_wall_s,initialized=False):
        self.visual.observe(frame,t,camera_pair,frame_wall_s,initialized=initialized)
        if initialized:self.gyro.observe(frame,t,camera_pair,frame_wall_s)
        else:
            # Consume only past gyro even before visual init; do not emit uninitialized poses.
            while self.gyro.pending is not None and self.gyro.pending[0]<=t:
                self.gyro.core.push_imu(*self.gyro.pending);self.gyro.pending=self.gyro._next()
    def close(self):
        visual=self.visual.close();gyro=self.gyro.close()
        assert gyro['causal'] and not gyro['future_camera_or_imu_used'] and not gyro['accelerometer_used']
        return visual
