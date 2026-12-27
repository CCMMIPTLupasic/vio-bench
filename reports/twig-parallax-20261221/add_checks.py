"""Estimate yaw without reference poses. Use only saved KLT, disparity, gyro and the upstream pose."""
from angles import pairs,setup,R,FB,ROUTES,fused
from directional import fit
import numpy as np
from concurrent.futures import ProcessPoolExecutor
MODES=['shuffle','normalized','softpoint','local']
def residual(v,U,K,T,fb):
    f=np.diag(K)[:2];c=K[:2,2]
    rays=np.column_stack(((v[:,2:4]-c)/f,np.ones(len(v))))
    xyz=rays@U.T
    dest=(v[:,4:6]-c)/f
    par=f*(T[:2]-dest*T[2])
    e=f*(xyz[:,:2]-xyz[:,2:]*dest)+par*v[:,6,None]
    mag=np.linalg.norm(par,axis=1)
    u=par/np.maximum(mag[:,None],1.e-10)
    along=(e*u).sum(1)
    across=(e[:,1]*u[:,0]-e[:,0]*u[:,1])
    var=.6**2+(.3*mag/fb)**2
    excess=np.maximum(0.,along**2-var)
    # Robust frame-level estimate of extra variance with no fixed pixel threshold.
    scatter=max(0.,(np.median(abs(along))/.67448975)**2-np.median(var))
    return excess,np.full_like(excess,scatter),np.array([np.median(abs(along)),np.median(abs(across)),np.median(var)**.5,np.median(mag*v[:,6]),len(v)])
def rotations(v,U,K,C,T,fb,forward):
    ext,scatter,feat=residual(v,U,K,T,fb)
    vals={}
    D=np.zeros((len(v),2,3))
    f=np.diag(K)[:2]
    c=K[:2,2]
    rays=np.column_stack(((v[:,2:4]-c)/f,np.ones(len(v))))
    xyz=rays@U.T; dest=(v[:,4:6]-c)/f
    D[:,:,:2]=np.diag(f)
    D[:,:,2]=-dest*f
    D*=v[:,6,None,None]
    z=(xyz[:,:2]-xyz[:,2:]*dest)*f
    w=np.ones(len(v))
    for j in range(3):
        H=np.einsum('ijk,ijl,i->kl',D,D,w)
        rhs=-np.einsum('ijk,ij,i->k',D,z,w)
        try:q=np.linalg.solve(H,rhs)
        except np.linalg.LinAlgError:q=np.zeros(3);break
        e=z+D@q
        w=1/(.6**2+(e*e).sum(1))
    local=residual(v,U,K,q,fb)[0]
    shuffled=np.random.default_rng(len(ext)+421).permutation(ext)

    for mode in ['base']+MODES:
        rv=fit(v[:,2:4],v[:,4:6],v[:,6]*fb,K,U,mode='isotropic' if mode in ('local','shuffle') else mode,excess={'shuffle':shuffled,'local':local}.get(mode,ext))
        if rv is None:continue
        r=R.from_rotvec(rv)*R.from_matrix(U)
        vals[mode]=C*(r.inv() if forward else r)*C.inv()
    return vals,feat
def compute(n):
    D,K,T,C,t,obs=setup(n)
    pre=np.load('inputs/'+n+'-ref.npz')['pre']
    np.testing.assert_array_equal(pre[:,0],t)
    rot=R.from_quat(pre[:,4:]);cam=rot*C
    p=pre[:,1:4]+rot.apply(T[:3,3])
    base=np.load('result/'+n+'-angles.npz')['base']
    out={m:base.copy() for m in ['base']+MODES}
    ok={m:np.zeros(len(base),bool) for m in out}
    feat=np.full((len(base),5),np.nan)
    for k in np.flatnonzero(np.isfinite(base[:,0])):
        U,pts=pairs(k,D,T,t,obs)
        f,a=rotations(pts[0],U,K,C,cam[k+1].inv().apply(p[k]-p[k+1]),FB[n],True)
        b,c=rotations(pts[1],U.T,K,C,cam[k].inv().apply(p[k+1]-p[k]),FB[n],False)
        feat[k]=.5*(a+c)
        for tag in out:
            if tag in f and tag in b:
                out[tag][k]=fused(f[tag],b[tag]).as_rotvec();ok[tag][k]=True
    np.testing.assert_array_equal(np.isfinite(base[:,0]),ok['base'])
    np.testing.assert_allclose(out['base'],base,atol=1.e-9)
    np.savez_compressed('result/'+n+'-compare.npz',**out,features=feat,**{'ok_'+k:v for k,v in ok.items()})
    print(n,[int(v.sum()) for v in ok.values()],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(compute,['city','sand','ponds','m3ed','winter','summer','rosario']))
