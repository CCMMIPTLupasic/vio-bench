"""Offline diagnostic of the slope of gyro error on turns; no transfer of GT to the estimator."""
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from replay import save
from pathlib import Path
def load(n):
    if n in ('sand','ponds','city','m3ed'):
        D=dict(np.load('inputs/'+n+'-obs.npz'));g=np.load('inputs/'+n+'-ref.npz')
        return dict(clock=D['t'],rates=D['rates'],stamps=D['stamps'],acc_t=g['stamps'],acc=g['acc'],gt=g['gt'])
    return dict(np.load('calibration/'+n+'.npz'))
def sample(a):
    t=a['clock'];g=a['gt'];st=a['stamps']
    t=t[(t>max(st[0],g[0,0]))&(t<min(st[-1],g[-1,0]))]
    interp=Slerp(g[:,0],R.from_quat(g[:,4:]))
    keep=(st>=t[0])&(st<=t[-1])
    ta=a.get('acc_t',st);ia=(ta>=t[0])&(ta<=t[-1]);up=interp(ta[ia]).apply(a['acc'][ia]).mean(0);up/=np.linalg.norm(up)
    G=interp(t)
    dt=np.diff(t)
    alltimes=np.unique(np.r_[t,st[keep]])
    j=np.searchsorted(st,alltimes[:-1],side='right')-1
    d=R.from_rotvec(a['rates'][j]*np.diff(alltimes)[:,None]).as_matrix()
    # Sequential exact increments on SO(3). Reset to GT axes only for scoring.
    M=np.eye(3);chain=[M]
    for x in d:
        M=np.dot(M,x);chain.append(M)
    r=R.from_matrix(np.asarray(chain)[np.searchsorted(alltimes,t)])
    project=lambda q:np.rad2deg(np.einsum('ij,j->i',q.as_rotvec(),up))
    w=project(G[1:]*G[:-1].inv())/dt
    err=project(G[:-1]*r[:-1].inv()*r[1:]*G[1:].inv())/dt
    return t[:-1],w,err
def fit(x,y):
    # Regression with intercept, robust residual scale and an optional angular acceleration nuisance.
    a=np.c_[np.ones(len(x)),x]
    b=np.linalg.lstsq(a,y,rcond=None)[0]
    for _ in range(8):
        d=y-np.einsum('ij,j->i',a,b);h=1.4826*np.median(abs(d-np.median(d)))
        u=(1+(d/(2.5*max(h,.00001)))**2)**-.5
        b=np.linalg.lstsq(a*u[:,None],y*u,rcond=None)[0]
    return b
def evaluate(n):
    t,x,y=sample(load(n))
    out=[]
    for k in [1,5,10,20]:
        m=len(x)//k
        xx=x[:m*k].reshape(-1,k).mean(1);yy=y[:m*k].reshape(-1,k).mean(1)
        bias,slope=fit(xx,yy)
        cut=np.arange(m)//max(1,round(10/(k*np.median(np.diff(t)))))
        leave=np.array([fit(xx[cut!=i],yy[cut!=i])[1] for i in np.unique(cut)])
        out.append(dict(route=n,steps=k,seconds=np.median(np.diff(t))*k,turn_std=xx.std(),rate_bias=bias,pct=100*slope,min_pct=100*min(leave),max_pct=100*max(leave),dt_gain_pct=100*fit(np.c_[xx,np.gradient(xx)],yy)[1]))
    print(n,np.round([x.std()]+[r['pct'] for r in out]+[out[2]['min_pct'],out[2]['max_pct']],4))
    return out
if __name__=='__main__':
    save('calibration.csv',sum(map(evaluate,('m3ed','ponds','sand','city','long','penno','hall_day','hall_night','penno_night','ritten','spot_easy','spot_hard')),[]))
