import sys
import trials
from models import *
from cells import mass

def accepts(mode,rows,K,noise):
    if mode=='quad':
        q=(rows[:,2]>K[0,2]).astype(int)+2*(rows[:,3]>K[1,2])
        return np.all(np.bincount(q,minlength=4)>0)
    if mode=='kish':
        return mass(rows,68)[0]>=noise.min_tracks
    if mode=='ellipse':
        # Is the optical axis inside the 1-sigma spatial ellipse of the anchors?
        v=rows[:,2:4]-K[:2,2]
        mu=v.mean(0)
        return mu@np.linalg.pinv(np.cov(v.T))@mu<=1
    raise ValueError(mode)

class Diverse(Motion):
    def common(self,K):
        return AnchorScale.common(self,K)
    def step(self,joint,p,g,r):
        gate,kind=self.mode.split('_')
        if r is None or len(r)<joint.noise.min_tracks or not accepts(gate,r,joint.K,joint.noise):
            motion=r
            if r is not None:
                motion=r.copy()
                motion[:,6]-=self.common(joint.K)/self.fb
            return joint.step(p,g,motion)
        self.mode=kind
        try:return super().step(joint,p,g,r)
        finally:self.mode=gate+'_'+kind
trials.Trial=Diverse
if __name__=='__main__':
    batch(ns[::-1],sys.argv[1:] or ['quad_free','kish_free','ellipse_free','quad_gain'])
