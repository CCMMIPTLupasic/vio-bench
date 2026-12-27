"""Held-out forward KLT reprojection errors for the local stereo motion model."""
from pathlib import Path
import numpy as np
from check_innovation import OLD,cache,cams,ms,ProcessPoolExecutor
import inspect
out=Path('samples');out.mkdir(exist_ok=True)
src=inspect.getsource(ms.fit)
assert src.count('return (estimate, p[3:6] / f.mean()) if rotation else estimate')==1
exec(src.replace('return (estimate, p[3:6] / f.mean()) if rotation else estimate','return p, estimate'))
def sample(n):
    o=dict(np.load(OLD/f'signals/{n}-obs.npz'))
    rows=np.split(o['rows'].astype(float),o['cut'][:-1])
    d=np.load(cache/f'{n}.npz')
    rng=np.random.default_rng(42)
    K=o['K'];f=K.diagonal()[:2];c=K[:2,2];outrows=[]
    for j in range(len(d['t'])):
        for i in [0,1]:
            k=2*j+i
            R=ms.camera_rotation(*o['t'][k:k+2],o['stamps'],o['rates'],o['T'])
            if R is None:continue
            L=rows[j];Q=L[(L[:,0]==i)&(L[:,1]==i+1)&(L[:,6]>0.)&np.isfinite(L).all(1)]
            if len(Q)<25:continue
            # One in five points withheld. No selection by test residual.
            test=np.zeros(len(Q),bool);test[rng.permutation(len(Q))[::5]]=True
            a=Q[:,2:4];b=Q[:,4:6];disp=Q[:,6]*cams[n][0]
            r=fit(a[~test],b[~test],disp[~test],K,R)
            if r is None:continue
            p,_=r
            X=((a[test]-c)/f)@R[:,:2].T+R[:,2]
            # Linearised stereo_fit relation on unseen tracks.
            Xc=X+(disp[test]+p[6])[:,None]*p[:3]+np.cross(p[3:6],X)/f.mean()
            y=(b[test]-c)/f
            residual=f*(Xc[:,:2]-Xc[:,2:]*y)
            u=f*(p[None,:2]-p[2]*y)
            un=np.linalg.norm(u,axis=1,keepdims=True)
            direction=u/np.maximum(un,1e-10)
            parallel=np.sum(residual*direction,axis=1,keepdims=True)*direction
            whiten=(residual-parallel)/.6+parallel/np.sqrt(.6**2+.3**2*un**2)
            ok=Xc[:,2]>.1
            rpx=residual[ok]/Xc[ok,2:]
            outrows.append(np.c_[np.full(len(rpx),o['t'][k+1]-o['t'][0]),rpx,whiten[ok]])
    matrix=np.vstack(outrows)
    np.save(out/(n+'-pixels.npy'),matrix)
    print(n,len(matrix),np.round(np.percentile(abs(matrix[:,1:3]),[50,95,99]),3),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(sample,cams))
