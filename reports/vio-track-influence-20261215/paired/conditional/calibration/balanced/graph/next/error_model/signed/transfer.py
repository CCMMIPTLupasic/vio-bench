"""Cross-sequence transfer of fixed k, q with the target's usual bias."""
import sys
from models import *
from tools.native_joint.turn_gain import TurnGain
from tools.native_joint.streaming import CourseStream
from run_stream import replay
from score import score
peer={'winter':'summer','summer':'winter','garden':'park','park':'garden'}
def stream(a,curve,kind):
    base_interval=CourseStream._interval
    base_correct=TurnGain.correct
    def record(self,t0,t):
        self.turn.dt=t-t0
        return base_interval(self,t0,t)
    def correct(self,anchor,increment,up,forward):
        w=increment.as_rotvec()@self.axes[:,1]/self.dt
        old=self.gain
        self.gain=float(np.clip(curve[1]+curve[2]*rate(w,kind),-.1,.1))
        try:return base_correct(self,anchor,increment,up,forward)
        finally:self.gain=old
    try:
        CourseStream._interval=record
        TurnGain.correct=correct
        return replay(a,'balanced-turn')
    finally:
        CourseStream._interval=base_interval
        TurnGain.correct=base_correct

