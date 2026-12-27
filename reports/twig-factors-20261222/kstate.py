"""Causal posterior over the accumulated heading error. All state units in degrees."""
import math
import numpy as np
from scipy.special import gammaln,expit
from scipy.linalg import block_diag
from pathlib import Path
import json

def config(tag):
    return np.array(json.loads(Path(__file__).with_name('temporal.json').read_text())[tag])

class Posterior:
    # Each 2-vector has coordinates [gyro error, TWIG error]. The observation is their difference.
    def __init__(self,C,guard=True,independent=False):
        self.C=C.copy()
        if independent:self.C[:,1,0]=self.C[:,0,1]=0.
        W,D,B,K,U,V,L=self.C
        self.P=block_diag(B,K,U,V,L,D*.5,np.zeros((1,1)))
        self.x=np.zeros(13)
        self.n=self.energy=0.
        self.guard=guard
    def advance(self,dt,rate,observed):
        W,D,B,K,U,V,L=self.C
        phi=np.exp(-dt/np.array([.5,4.,32.]))
        # New OU state at this instant. Previous endpoint still in x[10:12].
        f=np.r_[np.ones(4),np.repeat(phi,2),1.,1.,1.]
        p=self.P*np.outer(f,f)
        for k in range(3):
            i=4+2*k;p[i:i+2,i:i+2]+=(1-phi[k]**2)*self.C[4+k]
        x=self.x*f
        Z=np.zeros((2,13))
        Z[:,:12]=np.kron(np.array([1.,rate,1.,1.,1.,-.12/dt]),np.eye(2))
        # w = new boundary, v = instantaneous white error.
        # Joint prediction [new state (excluding I), I, two rate errors].
        y=Z@x
        G=np.einsum("ij,kj->ik",p,Z)
        G[10:12]=D*(.06/dt)
        S=np.einsum("ij,jk,lk->il",Z,p,Z)+W*(.12/dt)+D*(.5*(.12/dt)**2)
        P=p.copy();P[10:12]=0.;P[:,10:12]=0.;P[10:12,10:12]=.5*D
        x[10:12]=0.
        var=S[0,0]+S[1,1]-2*S[0,1]
        assert var>0
        ok=np.isfinite(observed)
        e=observed-y[0]+y[1] if ok else 0.
        if ok:
            self.energy+=e*e/var
            self.n+=1
        # Evidence ratio of common calibration vs an unknown variance multiplier
        # with inverse-gamma(1,1) prior. Tempering by this score is an optional guard.
        h=.5*self.n
        score=gammaln(1+h)-(1+h)*math.log1p(self.energy*.5)+.5*self.energy
        support=float(expit(-score)) if self.guard else 1.
        weight=dt*support if ok else 0.
        P[12,:]+=weight*G[:,1]
        P[:,12]+=weight*G[:,1]
        P[12,12]+=weight**2*S[1,1]
        G[12]+=weight*S[1]
        x[12]+=weight*y[1]
        if ok:
            cross=G[:,0]-G[:,1]
            x+=cross*(e/var)
            P-=np.outer(cross,cross)/var
        delta=x[-1]-self.x[-1]
        self.x=x;self.P=.5*(P+P.T)
        return -np.deg2rad(delta),support,x[-1],np.sqrt(max(0.,P[-1,-1])),e/np.sqrt(var)
def infer(z,tag,guard=True,independent=False):
    m=Posterior(config(tag),guard,independent)
    return np.array([m.advance(dt,w,d if ok else np.nan)for dt,w,d,ok in zip(z['dt'],z['rate'],z['d'],z['valid'])])
