"""Coexist with the production bias estimator. Substitute only the gain law."""
from models import *
from tools.native_joint.turn_check import CheckedTurn
from tools.native_joint.streaming import CourseStream
from run_stream import replay
from score import score
import cv2,sys
def replay_curve(a,kind,gate):
    base_update=CheckedTurn.update
    base_correct=CheckedTurn.correct
    base_interval=CourseStream._interval
    events=[]
    perf=[]
    def record(self,t0,t):
        val=base_interval(self,t0,t)
        self.turn.dt=t-t0
        return val
    def update(self):
        base_update(self)
        permitted=self.gain!=0
        self.curve=np.zeros(3)
        if (permitted or not gate) and min(len(self.history),len(self.samples))>=10:
            x=np.asarray(self.history)
            p=solve(x[:,0,1],x[:,1,1],kind)
            m=solve(*np.asarray(self.samples).T,kind)
            self.curve=.5*(p+m)
            if kind=='linear' and permitted:
                assert abs(self.curve[1]-self.gain)<1.e-9
        events.append([self.last-a['native'][0,0],permitted,*self.curve])
    def correct(self,anchor,increment,up,forward):
        if not hasattr(self,'curve') or not np.any(self.curve):return increment
        # The existing gain scales a signed change of heading. Evaluate
        # the incremental polynomial at the bias-corrected camera Y rate.
        w=increment.as_rotvec()@self.axes[:,1]/self.dt
        gain=self.curve[1]+self.curve[2]*rate(w,kind)
        old=self.gain
        self.gain=float(np.clip(gain,-.10,.10))
        perf.append([w,self.gain,gain])
        try:return base_correct(self,anchor,increment,up,forward)
        finally:self.gain=old
    CheckedTurn.update=update
    CheckedTurn.correct=correct
    CourseStream._interval=record
    try:
        p,y,h=replay(a,'balanced-turn-check')
    finally:
        CheckedTurn.update=base_update
        CheckedTurn.correct=base_correct
        CourseStream._interval=base_interval
    return p,y,h,np.array(events),np.array(perf).reshape(-1,3)
