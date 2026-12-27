"""Diagnostic only. Does local agreement survive removal of one smooth field per frame pair?"""
from labels import d,groups,write,ci
import sys
import numpy as np
from scipy.spatial.distance import cdist

def remove(x,n,e):
    # Project a 2D affine displacement field onto the line normals. The ridge
    # stabilizes unobservable directions. This intentionally uses labels and
    # is not an inference-time preprocessor. Test points enter the global fit.
    loc=np.column_stack([np.ones(len(x)),(x-[319.5,199.5])/240.])
    A=(loc[:,:,None]*n[:,None,:]).reshape(len(x),6)
    w=np.ones(len(x))
    for _ in range(6):
        B=A.T*w
        beta=np.linalg.solve(B@A+.1*np.eye(6),B@e)
        resid=e-A@beta
        w=1./np.maximum(1.,abs(resid)/1.5)
    return resid

def study(ds):
    data=np.load(d/('labelled.npz' if ds=='m3ed' else ds+'-labelled.npz'))
    a,e,n,t=data['rows'].astype(float),data['signed'],data['normal'],data['time']
    q=np.digitize(a[:,7],[.5,.75,.85,.9,.95,.99,.99999])
    radius=np.linalg.norm(a[:,3:5]-[319.5,199.5],axis=1)
    flow=np.log1p(np.linalg.norm(a[:,3:5]-a[:,5:7],axis=1))
    results={}
    for idx in groups(a):
        if len(idx)<30:continue
        X=a[idx,3:5];D=cdist(X,X);np.fill_diagonal(D,np.inf)
        k=D.argmin(1)
        matched=np.ones_like(D,dtype=bool)
        for feature,band in ((q,.01),(flow,.45),(radius,55.)):
            u=feature[idx]
            matched&=abs(u[k,None]-u)<band
        normals=n[idx]
        dot=np.einsum('ij,kj->ik',normals,normals)
        for mode,err in [('raw',e[idx]),('affine',remove(X,normals,e[idx]))]:
            bad=abs(err)>2
            anchor=bad&(D.min(1)<=20.)
            aligned=(err[:,None]*err[None,:]*dot)>0
            near=bad[k]
            agree=aligned[np.arange(len(k)),k]&near
            for hi in [80,1000]:
                control=matched&(D>20)&(D<=hi)
                count=control.sum(1)
                ok=(count>0)&anchor
                if not ok.any():continue
                results.setdefault((mode,hi),[]).append(np.c_[t[idx],near,(control&bad).sum(1)/count.clip(1),agree,(control&bad&aligned).sum(1)/count.clip(1)][ok])
    for (mode,hi),obs in results.items():
        clock,x,y,signa,signb=np.concatenate(obs).T
        lo,up=ci(clock,x-y)
        yield dict(ds=ds,field=mode,max_px=hi,n=len(clock),near=x.mean(),control=y.mean(),gap=(x-y).mean(),lo=lo,hi=up,sign_near=signa.sum()/x.sum(),sign_control=signb.sum()/y.sum())

if __name__=='__main__':
    rows=[row for ds in ['m3ed']+sys.argv[1:] for row in study(ds)]
    write('detrend.csv',rows)
    for row in rows:print(row['ds'],row['field'],row['max_px'],row['n'],*[round(row[k],3) for k in ('near','control','lo','hi','sign_near','sign_control')])
