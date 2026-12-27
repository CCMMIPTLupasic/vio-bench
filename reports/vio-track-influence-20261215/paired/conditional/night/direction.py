"""Frame-pair translation-axis study with fixed gyro rotation. No depth or trajectory optimizer."""
import sys
import numpy as np
from scipy.linalg import solve
from scipy.spatial.distance import cdist
from scipy.spatial.transform import Rotation,Slerp
from labels import d,groups,write,ci,fresh
from likelihood import margin
from rays import rotations,ray_error

def estimate(source,target,K,R,init,sd,spatial,method):
    f=K[0,0]
    assert abs(K[1,1]-f)<1.e-6
    def rays(x):return np.c_[(x-K[:2,2])/f,np.ones(len(x))]
    a=np.einsum('ij,kj->ki',R,rays(source))
    b=rays(target)
    C=np.cross(a,b)
    axis=init
    for _ in range(5):
        h=np.cross(axis,a)[:,:2]
        norm=np.linalg.norm(h,axis=1)
        n=h/np.maximum(norm[:,None],1.e-8)
        J=C*(f/np.maximum(norm,.06)/sd)[:,None]
        err=np.einsum('ij,j->i',J,axis)
        J=J/np.sqrt(1.+err[:,None]**2/4.)
        if method=='density':
            J=J/np.sqrt(1.+spatial.sum(1,keepdims=True))
        if method=='common':
            from tools.track_influence.common_mode import solve_shared
            WJ=solve_shared(n,J,spatial)
        elif method in ('correlated','shuffle'):
            V=spatial*np.einsum('ik,jk->ij',n,n)
            np.fill_diagonal(V,1.)
            WJ=solve(V,J,assume_a='pos',check_finite=False)
        else:WJ=J
        H=np.einsum('ij,ik->jk',J,WJ)
        axis=np.linalg.eigh(H)[1][:,0]
    return axis

def case(ds,coeff):
    mask=ds=='m3ed'
    data=np.load(d/('labelled.npz' if mask else ds+'-labelled.npz'))
    a,t=data['rows'].astype(float),data['time']
    if mask:
        clock=fresh()[2]
        imu=np.load(d/'m3ed-imu.npz')
        gt=np.load(d/'ref.npz')['gt']
    else:
        clock=np.load(d/(ds+'-fresh.npz'))['clock']
        imu=np.load(d/(ds+'.npz'))
        gt=imu['gt']
    K,T=imu['K'],imu['T']
    G,gaps=rotations(clock,K,T,imu['stamps'],imu['rates'])
    pos=np.column_stack([np.interp(clock,gt[:,0],gt[:,j]) for j in [1,2,3]])
    Q=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(clock.clip(gt[0,0],gt[-1,0]))
    center=pos+Q.apply(T[:3,3])
    cam=Q.as_matrix()@T[:3,:3]
    x=np.c_[np.ones(len(a)),np.log(a[:,1]-a[:,0]),np.log1p(100*(1-a[:,7])),np.log1p(np.linalg.norm(a[:,5:7]-a[:,3:5],axis=1))]
    sd=np.exp(np.einsum('ij,j->i',x,coeff))
    rng=np.random.default_rng(16)
    for ids in groups(a):
        s,k=a[ids[0],:2].astype(int)
        if len(ids)<30 or gaps[k]!=gaps[s] or (mask and k<600): continue
        vector=cam[k].T@(center[s]-center[k])
        length=np.linalg.norm(vector)
        assert length>.02
        unit=vector/length
        src=a[ids,3:5];dst=a[ids,5:7]
        spatial=.78*np.exp(-.5*(cdist(src,src)/40.)**2)
        np.fill_diagonal(spatial,0.)
        j=rng.permutation(len(ids))
        perm=spatial[np.ix_(j,j)]
        for source,R in [('gyro',G[k].T@G[s]),('reference',cam[k].T@cam[s])]:
            axis=ray_error(src,dst,a[ids,7],K,R)[2]
            err=lambda v:np.degrees(np.arccos(min(1.,abs(unit@v))))
            row=dict(ds=ds,rotation=source,s=s,t=k,clock=t[ids[0]],length=length,n=len(ids),standard=err(axis))
            for method in ('diagonal','correlated','shuffle','density'):
                v=estimate(src,dst,K,R,axis,sd[ids],perm if method=='shuffle' else spatial,method)
                row[method]=err(v)
            yield row

def run(datasets):
    z=np.load(d/'labelled.npz')
    _,coef=margin(z['rows'].astype(float),z['signed'],z['rows'][:,1]<=500)
    rows=[];stats=[]
    for ds in datasets:
        study=list(case(ds,coef))
        rows.extend(study)
        for ref in ('gyro','reference'):
            subset=[w for w in study if w['rotation']==ref]
            values=lambda k:np.array([w[k] for w in subset])
            for method in ('standard','diagonal','correlated','shuffle','density'):
                error=values(method)
                assert np.isfinite(error).all()
                gain=values('diagonal')-error
                lo,hi=ci(values('clock'),gain)
                r=dict(ds=ds,rotation=ref,method=method,n=len(error),mean=error.mean(),median=np.median(error),p90=np.percentile(error,90),over10=np.mean(error>10),gain=gain.mean(),lo=lo,hi=hi)
                stats.append(r)
                print(ds,ref,method,len(error),*[round(r[k],4) for k in ('mean','median','p90','gain','lo','hi')])
    write('direction.csv',stats);write('axis_pairs.csv',rows)
if __name__=='__main__':run(['m3ed']+sys.argv[1:])
