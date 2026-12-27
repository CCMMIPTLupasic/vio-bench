"""Estimate camera-Y gyro innovations on previously completed motion intervals."""
from pathlib import Path
import numpy as np
from scipy.linalg import solveh_banded
from angular import segments
from score import load, routes
from tools.native_joint.turn_check import _rotation
from tools.native_joint.motion_bias import integrate
import csv
folder=Path(__file__).resolve().parent
def write(name,rows):
    with open(folder/name,'w') as f:
        out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)
def read(name):
    with open(folder/name) as f:return list(csv.DictReader(f))

def series(a):
    x=a['native']; t=x[:,0]; C=a['T'][:3,:3]
    times=a['stamps']
    start=t.searchsorted(times[0])
    R=integrate(t[start:],times,a['rates'])
    raw=np.einsum('ij,j->i',a['rates'],C[:,1])
    endpoint=raw[times.searchsorted(t,side='right')-1]
    def row(i,j,gyro,visual):
        dt=t[j]-t[i]
        v=np.linalg.norm(x[j,1:4]-x[i,1:4])/dt
        return [t[i]-t[0],t[j]-t[0],gyro,v*gyro,(endpoint[j]-endpoint[i])/dt,visual-gyro,v]
    left=start
    prev={}
    for j in range(start+1,len(t)):
        if t[j]-t[left]>=.5:
            prev[j]=left
            left=j
    graph=np.array([row(prev[j],j,g[1],v[1]) for j,_,g,v in segments(a)])
    pnp=[]
    for i,points in a['obs'].items():
        j=i+2
        if i<start or j>=len(x):continue
        dt=t[j]-t[i]
        if np.linalg.norm(x[j,1:4]-x[i,1:4])<=.15*dt:continue
        matches=points.astype(float)
        pair=[]
        for k in (0,1):
            q=_rotation(matches[(matches[:,0]==k)&(matches[:,1]==k+1)],a['K'])
            if q is None:break
            pair.append(q)
        if len(pair)==2:
            g=(R[i-start].inv()*R[j-start]).as_rotvec()@C[:,1]/dt
            v=(pair[1]*pair[0]).inv().as_rotvec()[1]/dt
            pnp.append(row(i,j,g,v))
    pnp=np.array(pnp)
    for z in [graph,pnp]:
        assert np.all(np.diff(z[:,1])>0) and np.isfinite(z).all()
    return dict(graph=graph,pnp=pnp)

# Features omega, v omega, angular acceleration. Units rad/s and metres.
default_sd=np.array([.03,.01,.010])
def estimate(z,terms='kcd',walk=1.e-5,sd=default_sd):
    """IRLS with a random walk intercept. Marginalize it by a banded solve."""
    idx=[i for i,k in enumerate('kcd') if k in terms]
    X=z[:,np.array(idx)+2];y=z[:,5];t=z[:,1]
    coef=np.zeros(len(idx)); b=np.full(len(y),np.median(y))
    prior=sd[idx]
    for _ in range(6):
        res=y-b-np.einsum('ij,j->i',X,coef)
        scale=max(.001,1.4826*np.median(abs(res)))
        weight=1/np.sqrt(1+(res/(1.5*scale))**2)
        D=np.column_stack([y,X])
        if walk>0.:
            ridge=(scale/walk)**2/np.diff(t)
            band=np.zeros((2,len(t)))
            band[0]=weight+np.r_[0.,ridge]+np.r_[ridge,0.]
            band[1,:-1]=-ridge
            smoothed=solveh_banded(band,weight[:,None]*D,lower=True)
        else:
            smoothed=np.broadcast_to(np.average(D,axis=0,weights=weight),D.shape)
        marginal=weight[:,None]*(D-smoothed)
        normal=np.einsum('ni,nj->ij',X,marginal)
        H=normal[:,1:]+np.diag((scale/prior)**2)
        coef=np.linalg.solve(H,normal[:,0])
        b=smoothed[:,0]-np.einsum('ij,j->i',smoothed[:,1:],coef)
    theta=np.zeros(4); theta[0]=b[-1]; theta[1:][idx]=coef
    spread=np.zeros(3); spread[idx]=scale*np.sqrt(np.diag(np.linalg.inv(H)))
    return theta,spread

def mask(z,t,method):
    return z[(z[:,1]<=t+1.e-7) if method=='graph' else (z[:,1]<t-1.e-7)][-1024:]
def predict(z,p):
    return p[0]+np.einsum('ij,j->i',z[:,2:5],p[1:])
def stats(z):
    x=z[:,2];v=z[:,6];energy=x*x
    vbar=np.average(v,weights=energy)
    return dict(n=len(z),corr=np.corrcoef(x,x*v)[0,1],speed=vbar,
                spread=np.sqrt(np.average((v-vbar)**2,weights=energy)),
                pos=int(sum(x>np.deg2rad(3))),neg=int(sum(x<np.deg2rad(-3))))
