"""One causal calibration update after each TWIG motion packet."""
import numpy as np
from tools.native_joint import joint_packet as jp
from tools.native_joint.disparity_bias import _fit
from tools.native_joint.soft_disparity import SoftDisparity


def choose(kind, used, ratios, parallax, epi, noise, rng):
    n=len(used)
    if kind=='all':
        return np.ones(n,bool)
    if kind=='used':
        return used.copy()
    if kind=='rest':
        return ~used
    if kind.startswith('random'):
        m=np.zeros(n,bool)
        m[rng.choice(n,used.sum(),replace=False)]=True
        return m
    if kind in ('pred','both'):
        # Match the number selected by the real parallax while reranking
        # geometrically admissible points with predicted image displacement.
        ok=(ratios>.3)&(ratios<3)&(epi<noise.cross_track_px)
        idx=np.flatnonzero(ok)
        predicted=np.sqrt(np.maximum(0.,parallax[idx]**2-epi[idx]**2))/ratios[idx]
        order=np.argsort(predicted,kind='stable')
        other=np.zeros(n,bool)
        other[idx[order[-used.sum():]]]=True
        return other if kind=='pred' else other|used
    raise ValueError(kind)


def stratified(rows,count):
    # Cover each directed edge and keep the empirical frequencies of disparity.
    order=np.lexsort((rows[:,6],rows[:,1],rows[:,0]))
    sel=np.zeros(len(rows),bool)
    sel[order[((np.arange(count)+.5)*len(rows)/count).astype(int)]]=True
    return sel


class Split(SoftDisparity):
    def __init__(self, fb,width,mode):
        super().__init__(fb,width,'shrink')
        self.kind,self.policy=mode.split('_')
        self.fit=_fit
        self.likelihood=None
        if self.kind in ('raw','quantile','moment','gauss'):
            from tools.native_joint.conditional import _fit as corrected
            self.likelihood,self.kind=self.kind,'used'
            self.fit=corrected
        if self.kind.startswith('latent'):
            from tools.native_joint.latent import _fit as latent
            self.fit=latent
            self.kind=self.kind[6:]
        self.rng=np.random.default_rng(int(self.kind[6:] or 0) if self.kind.startswith('random') else 0)
        self.trace=[]

    def common(self,K):
        if self.policy=='b':return float(self.theta[0])
        if self.policy=='zero':return 0.
        if self.policy=='soft':return super().common(K)
        raise ValueError(self.policy)

    def step(self,joint,packet,gyro,rows):
        if rows is None or not len(rows):return joint.step(packet,gyro,rows)
        K,T,noise=joint.K,joint.T,joint.noise
        q=self.common(K)
        if np.any(rows[:,6]<=q/self.fb):q=0.
        motion=rows.copy()
        motion[:,6]-=q/self.fb
        start=joint.start.copy()
        result=joint.step(packet,gyro,motion)
        entry=[packet[0,0],q,*self.theta,*np.sqrt(self.cov.diagonal()),0,0,0,0]
        self.trace.append(entry)
        if joint.covariance is None:return result
        p=jp.bridge(packet,gyro) if result[1][0] else packet
        _,rat,px,epi=jp.measure(p,motion,K,T)
        used,count=jp._support(rat,px,epi,noise)
        assert count==result[1][2] and count>=noise.min_tracks
        if self.kind=='strata':
            sel=stratified(rows,count)
        elif self.kind=='rank':
            from tools.native_joint.rank_support import rank_support
            sel=rank_support(rat,px,epi,noise,motion,self.fb,count)
        else:
            sel=choose(self.kind,used,rat,px,epi,noise,self.rng)
        entry[6:9]=count,sel.sum(),(sel&used).sum()
        if sel.sum()<noise.min_tracks:return result
        cal=rows[sel].copy()
        cal[:,6]-=(self.theta[0]+self.theta[1]*(cal[:,2]-K[0,2])/K[0,0])/self.fb
        kwargs={}
        if self.likelihood:
            from tools.native_joint.conditional import margin
            kwargs=dict(gap=margin(used,rat,px,epi,noise)[cal[:,6]>0.],method=self.likelihood)
        cal=cal[cal[:,6]>0.]
        if len(cal)<noise.min_tracks or len(np.unique(np.min(cal[:,:2],axis=1)))<2:return result
        _,r,_,_=jp.measure(p,cal,K,T)
        good=(r>.3)&(r<3.)
        if good.sum()<noise.min_tracks:return result
        gain=jp._weighted_median(r[good],jp._ray_weights(cal[good],K,noise.ray_power))
        try:
            fit=self.fit(p,gyro,cal,joint,gain,self.fb,start,self.cov,**kwargs)
            if fit is None:return result
            delta,cov=fit
            if np.isfinite(delta).all() and np.isfinite(cov).all():
                np.linalg.cholesky(cov)
                self.theta+=delta
                self.cov=cov
                self.updates+=1
                entry[-1]=1
        except np.linalg.LinAlgError:pass
        return result

    def summary(self,K):
        return dict(trace=np.array(self.trace),theta=self.theta,cov=self.cov,updates=self.updates)
