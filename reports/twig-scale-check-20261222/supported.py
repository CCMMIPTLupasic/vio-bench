from models import *
import trials,sys

def coverage(rows,K):
    quad=(rows[:,2]>K[0,2]).astype(int)+2*(rows[:,3]>K[1,2])
    return np.bincount(quad,minlength=4).min()
class Support(Motion):
    def __init__(self,fb,mode):
        super().__init__(fb,mode)
        self.rule, self.profile = mode.split('_')
        self.ready=False;self.rich=0;self.total=0;self.counts=[]
    def common(self,K):
        old=AnchorScale.common(self,K)
        if self.rule=='start' and not self.ready:return 0.
        if self.rule=='check' and self.rich<2:return 0.
        if self.profile=='old':return old
        # Conservative rule when offset is hard to distinguish from zero.
        # Test whether allowing a signed shift even across zero is supported.
        x=320./K[0,0]
        h=np.array([1.,-np.copysign(x,self.theta[1])])
        d=h@self.theta
        sd=np.sqrt(h@self.cov@h)
        if self.profile=='signed':return d if d < -1.96*sd else old
        if self.profile=='edge':
            h[1]=x;d=h@self.theta
            return d if d< -1.96*np.sqrt(h@self.cov@h) else old
        raise ValueError(self.profile)
    def step(self,joint,p,g,r):
        if r is None or len(r)<joint.noise.min_tracks:return joint.step(p,g,r)
        supported=coverage(r,joint.K)>=joint.noise.min_tracks
        before=self.cov.copy()
        if self.rule=='strict' and not supported:
            rows=r.copy();rows[:,6]-=self.common(joint.K)/self.fb
            return joint.step(p,g,rows)
        original=self.mode;self.mode='free'
        try:result=super().step(joint,p,g,r)
        finally:self.mode=original
        if not np.array_equal(before,self.cov):
            self.ready |= supported;self.rich+=int(supported);self.total+=1
        return result
trials.Trial=Support
if __name__=='__main__':
    batch(ns[::-1],sys.argv[1:] or ['strict_old','check_old','check_signed','check_edge'])
