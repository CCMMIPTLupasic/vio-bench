"""Causal estimators for the scale consistency term in TWIG."""
import numpy as np
from types import SimpleNamespace
from collections import deque
from playback import MotionScale,ms

def motion(t,v,f):
    """Same 3/6 s contrast and precision proxy as the strict implementation."""
    out=np.zeros((len(t),4)); win=deque()
    for i,ti in enumerate(t):
        if not np.isfinite(f[i]).all() or (win and ti-win[-1].time>=1.):win.clear()
        if not np.isfinite(f[i]).all():continue
        win.append(SimpleNamespace(time=ti,velocity=v[i],force_mean=f[i]))
        while ti-win[0].time>6.:win.popleft()
        if ti-win[0].time<.8*6 or len(win)<5:continue
        dt=ti-t[i-1]
        a,u=MotionScale._measure([x for x in win if ti-x.time<=3.])
        b,w=MotionScale._measure(win)
        z=.5*(a+b)
        p=2*u*w/(u+w+1.e-12)/(1+((a-b)/.10)**2)/(1+(z/.20)**2)
        out[i]=[z,p*dt/3.,dt,np.exp(-dt/45.*min(1.,p/10.))]
    return out

def optical(clock,fit):
    """Residual disparity and sensitivity. Preserve original bidirectional guards."""
    channels=[]
    for key in ['all','pixel6']:
        hist=ms.History();rows=[];short=deque()
        for i,t in enumerate(clock):
            sample=fit[key][i]
            if i and t-clock[i-1]>=1.:hist=ms.History();short.clear()
            base=hist.update(t,sample,.20,.30)[1]
            if hist.items and hist.items[-1][0]==t:short.append(hist.items[-1])
            while short and t-short[0][0]>1.:short.popleft()
            h=np.clip(np.median([x[3] for x in short]),.001,.4) if short else np.nan
            if len(hist.items)>=4:
                _,offset,info,response=np.array(hist.items).T
                delta=np.median(offset);spread=max(1.4826*np.median(abs(offset-delta)),1/np.sqrt(np.median(info)))/np.sqrt(len(offset))
                beta=np.sign(delta)*max(0.,abs(delta)-2*spread)
                slow=np.clip(np.median(response),.001,.40)
            else:beta=0.;slow=np.nan
            if not np.isfinite(h):h=slow
            cur=np.clip(-beta*h,-.20,.20) if np.isfinite(h) else 0.
            rational=np.clip(cur/max(.25,1.-cur),-.20,.20)
            rows.append([base,cur,rational,h,slow,beta])
        channels.append(np.array(rows))
    a,b=channels
    agree=np.where(a[:,:3]*b[:,:3]>0,np.sign(a[:,:3])*np.minimum(abs(a[:,:3]),abs(b[:,:3])),0.)
    h=a[:,3].copy()
    h=np.where(np.isfinite(h)&np.isfinite(b[:,3]),.5*(h+b[:,3]),np.where(np.isfinite(h),h,b[:,3]))
    for i in range(len(h)):
        if not np.isfinite(h[i]):h[i]=h[i-1] if i and clock[i]-clock[i-1]<1. else .15
    return dict(s=agree[:,0],cur=agree[:,1],rational=agree[:,2],h=h,wide=a,fast=b)

def estimate(z,h,mode,q=.005,k=.30):
    """Information filter; s correction = -h beta under residual disparity beta."""
    J=Y=0.; S=np.zeros(len(z));hp=h[0]
    px=mode.startswith('beta')
    for i,(y,w,dt,decay) in enumerate(z):
        if dt==0:J=Y=0.;hp=h[i];continue
        H=-h[i] if px else 1.
        if mode in ('base','beta_old'):
            discount=decay
        else:
            Q=(q/.15)**2*dt if px else q*q*dt+(k*(h[i]-hp))**2
            discount=1./(1.+J*Q)
        hp=h[i]
        J=discount*J+w*H**2
        Y=discount*Y+w*H*y
        prior=.30**-2 if px else .05**-2
        S[i]=H*Y/(prior+J)
    return S
