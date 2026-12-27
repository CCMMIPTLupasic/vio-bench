"""Controlled changes in the right image geometry, keyed by acquisition time."""
import cv2,numpy as np
from threading import local

def install(pattern):
    from tools.native_joint import stereo_input
    old=stereo_input.matcher
    prior=stereo_input.StereoReader._prior
    ts=local()
    def before(self,base,stamp,name):
        ts.seconds=float(stamp)*1.e-9
        return prior(self,base,stamp,name)
    class Perturbed:
        def __init__(self,settings):self.base=old(settings)
        def compute(self,L,R):
            h,w=R.shape
            t=ts.seconds
            if pattern in ('yaw','yawneg'):
                angle=(1 if pattern=='yaw' else -1)*.002
                K=np.array([[528.7270596151636,0.,319.5],[0.,528.7270596151636,199.5],[0.,0.,1.]])
                rot=cv2.Rodrigues(np.array([0.,angle,0.]))[0]
                out=cv2.warpPerspective(R,K@rot@np.linalg.inv(K),(w,h))
            else:
                x=y=0.
                if pattern=='jump':x=0 if t<35 else (1 if t<75 else -1)
                elif pattern=='wave':x=np.sin(2*np.pi*t/80.)
                elif pattern=='vertical':y=2.
                else:raise ValueError(pattern)
                out=cv2.warpAffine(R,np.array([[1.,0.,-x],[0.,1.,-y]]),(w,h))
            return self.base.compute(L,out)
    stereo_input.StereoReader._prior=before
    stereo_input.matcher=Perturbed
