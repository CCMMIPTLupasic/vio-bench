"""Recompute the bidirectional weighted KLT rotations and their local covariance."""
from angles import setup,pairs,R,FB,fused
from fit_cov import fit
from reestimate import residual
from prior import CAL
from replay import ROUTES,save
from native.gravity_window import ForceIntegral
from scipy.spatial.transform import Slerp
from concurrent.futures import ProcessPoolExecutor
import numpy as np

def measure_pair(pts,K,C,U,trans,axis,fb,weighted):
    estimates=[];var=[];dist=[]
    for j,(v,H,T) in enumerate(zip(pts,[U,U.T],trans)):
        ext=residual(v,H,K,T,fb)[0] if weighted else None
        fit_result=fit(v[:,2:4],v[:,4:6],v[:,6]*fb,K,H,mode='softpoint' if weighted else 'base',excess=ext)
        if fit_result is None:return
        rot,P,d,_=fit_result
        r=R.from_rotvec(rot)*R.from_matrix(H)
        jac=C.inv().apply(axis)
        if not j:jac=-r.apply(jac)
        var.append(jac@P@jac);dist.append(d)
        estimates.append(C*(r if j else r.inv())*C.inv())
    gap=(estimates[0]*estimates[1].inv()).as_rotvec()@axis
    return fused(*estimates),np.sqrt(np.mean(var)),abs(gap),np.mean(dist)

def extract(n):
    if n in ROUTES:
        D,K,T,C,t,obs=setup(n)
        ref=np.load('inputs/'+n+'-ref.npz')
        pre=ref['pre'];acc=ref['acc'];gt=ref['gt'];fb=FB[n]
        o=np.load('result/'+n+'-measurement.npz')
        expected=np.load('result/'+n+'-compare.npz')['softpoint']
    else:
        D=dict(np.load('extra/'+n+'.npz'));K=D['K'];T=D['T'];C=R.from_matrix(T[:3,:3]);t=D['t']
        obs=np.split(D['rows'].astype(float),D['cut'][:-1])
        pre=D['pre'];acc=D['acc'];fb=float(D['fb']);gt=D['gt']
    rot=R.from_quat(pre[:,4:]);cam=rot*C;p=pre[:,1:4]+rot.apply(T[:3,3])
    F=ForceIntegral(D['stamps'],acc)
    G=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0])) if n not in ROUTES[4:] else None
    cols='dt omega z sigma rev repro fallback jitter old graph pre truth'.split()
    out={k:np.full(len(t)-1,np.nan) for k in cols}
    for k,dt in enumerate(np.diff(t)):
        out['dt'][k]=dt
        F.advance(t[k],rot[k])
        if n in ROUTES:
            axis=o['axis'][k]
            if not np.isfinite(o['omega'][k]):continue
        else:
            if np.linalg.norm(F.impulse)<1.e-8:continue
            axis=rot[k].inv().apply(F.impulse/np.linalg.norm(F.impulse))
        U,pts=pairs(k,D,T,t,obs)
        if U is None:continue
        g=C*R.from_matrix(U).inv()*C.inv()
        def delta(q):return np.rad2deg((q*g.inv()).as_rotvec()@axis/dt)
        out['omega'][k]=np.rad2deg(g.as_rotvec()@axis/dt)
        if n in ROUTES:
            for field in ('old','graph','pre'):out[field][k]=np.rad2deg(o[field][k])
        if G is not None and t[k]>=gt[0,0] and t[k+1]<=gt[-1,0]:
            out['truth'][k]=delta(G[k].inv()*G[k+1])
        i,j=D['stamps'].searchsorted(t[k:k+2],side='right')-1
        out['jitter'][k]=np.rad2deg(np.linalg.norm(D['rates'][j]-D['rates'][i]))/dt
        if min(map(len,pts))<20:continue
        tr=[cam[k+1].inv().apply(p[k]-p[k+1]),cam[k].inv().apply(p[k+1]-p[k])]
        if n in ROUTES:
            if not np.isfinite(expected[k,0]):continue
        elif measure_pair(pts,K,C,U,tr,axis,fb,False) is None:continue
        v=measure_pair(pts,K,C,U,tr,axis,fb,True)
        out['fallback'][k]=int(v is None)
        if v is None:v=measure_pair(pts,K,C,U,tr,axis,fb,False)
        q,sd,rev,dist=v
        if n in ROUTES:np.testing.assert_allclose(q.as_rotvec(),expected[k],atol=1.e-9,rtol=0.)
        out['z'][k]=delta(q)
        out['sigma'][k]=np.rad2deg(sd/dt)
        out['rev'][k]=np.rad2deg(rev/dt)
        out['repro'][k]=dist
    if n in ROUTES:
        np.testing.assert_allclose(out['omega'],np.rad2deg(o['omega']),atol=1.e-8)
    np.savez_compressed('obs/'+n+'.npz',**out)
    print(n,np.isfinite(out['omega']).sum(),np.isfinite(out['z']).sum(),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(extract,list(CAL)+ROUTES))
