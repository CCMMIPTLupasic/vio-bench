import numpy as np
from scipy.spatial.transform import Rotation as R
from angular import fit,camera_rotation
from geometry import FB,ROUTES
from concurrent.futures import ProcessPoolExecutor
def measure(v,U,forward,K,C,fb,**options):
    op=fit(v[:,2:4],v[:,4:6],v[:,6]*fb,K,U,**options)
    if op is None:return
    est=R.from_rotvec(op)*R.from_matrix(U)
    return C*(est.inv() if forward else est)*C.inv()
def fused(x,y):
    if x is None or y is None:return
    return x*R.from_rotvec(.5*(x.inv()*y).as_rotvec())
def oriented(U,pts,K,C,fb,**options):
    return fused(measure(pts[0],U,True,K,C,fb,**options),measure(pts[1],U.T,False,K,C,fb,**options))
def setup(n):
    D=dict(np.load('inputs/'+n+'-obs.npz'))
    K,T=D['K'],D['T'];C=R.from_matrix(T[:3,:3])
    t=np.load('data/'+n+'.npz')['poses'][:,0]
    np.testing.assert_allclose(t,D['t'][:len(t)],atol=2.e-6,rtol=0.)
    obs=np.split(D['rows'].astype(float),D['cut'][:-1])
    return D,K,T,C,t,obs
def pairs(k,D,T,t,obs):
    U=camera_rotation(t[k],t[k+1],D['stamps'],D['rates'],T)
    j=k%2;L=obs[k//2]
    pts=[L[(L[:,0]==i)&(L[:,1]==b)] for i,b in ((j,j+1),(j+1,j))]
    return U,pts
def calculate(n):
    D,K,T,C,t,obs=setup(n)
    cache=dict(np.load('inputs/'+n+'-turn.npz'))
    fields=['base','odr','trim','soft','depth']
    out={m:np.full((len(t)-1,3),np.nan) for m in fields}
    for k in range(len(t)-1):
        U,pts=pairs(k,D,T,t,obs)
        if U is None:continue
        for tag in fields:
            z=pts;ops={}
            if tag=='trim':
                z=[]
                for v in pts:
                    h=np.linalg.norm(v[:,4:6]-v[:,2:4],axis=1)
                    z.append(v[np.sort(h.argsort()[:int(.75*len(h))])])
            if tag=='odr':ops=dict(odr=True)
            if tag=='soft':
                # 1% relative error in optical flow, added in quadrature
                ops=dict(relative=.01)
            if tag=='depth':ops=dict(odr=True,sd=.6)
            a=oriented(U,z,K,C,FB[n],**ops)
            if a is not None:out[tag][k]=a.as_rotvec()
    np.testing.assert_array_equal(np.isfinite(out['base'][:,0]),cache['valid'])
    np.testing.assert_allclose(np.nan_to_num(out['base']),cache['increments'],atol=1.e-7)
    np.savez_compressed('result/'+n+'-angles.npz',**out)
    print(n,len(t)-1,[np.isfinite(x[:,0]).sum().item() for x in out.values()],flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(calculate,['sand','ponds','city','m3ed','summer','winter','rosario']))
