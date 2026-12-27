"""Measure four-view closure for selected anchors. No reference motion is needed."""
import os,numpy as np,cv2
from functools import lru_cache
from pathlib import Path
from match import lk,norm
from concurrent.futures import ProcessPoolExecutor
@lru_cache(maxsize=8)
def img(n,k,c):
    a=cv2.imread(str(Path(os.environ['FRAMES'])/n/f'{k:05d}-{c}.png'),0)
    assert a is not None
    return a
def path(a,b,u,init,level):
    v,s=lk(a,b,u,init,17,level)
    r,t=lk(b,a,v,u,17,level)
    h,w=a.shape
    ok=s&t&(norm(r-u)<.5)&(v>=13).all(1)&(v<[w-13,h-13]).all(1)
    return v,ok
def probe(n,k1,k2,r,fb):
    u=r[:,2:4];v=r[:,4:6];d=r[:,6]*fb
    left,right=img(n,k1,0),img(n,k1,1)
    left2,right2=img(n,k2,0),img(n,k2,1)
    uR,src=path(left,right,u,u-np.c_[d,d*0],1)
    ds=u[:,0]-uR[:,0]
    src&=(abs(uR[:,1]-u[:,1])<1)&(ds>0)
    vR,tempo=path(right,right2,uR,uR,3)
    vL,end=path(right2,left2,vR,vR+np.c_[ds,ds*0],1)
    end&=(abs(vL[:,1]-vR[:,1])<1)&(vL[:,0]>vR[:,0])
    return np.column_stack([vL-v,src,tempo,end,ds-d])
def run(n):
    base=Path(os.environ['PRE'])
    obs=np.load('inputs/'+n+'-obs.npz')
    imu=np.load(Path(os.environ['FRAMES'])/n/'imu.npz')
    fb=imu['fb'].item()
    np.testing.assert_allclose(imu['K'],obs['K'])
    np.testing.assert_allclose(imu['clock'],obs['t'],atol=1.e-7,rtol=0.)
    z=np.load(base/'measurements'/f'{n}-stencil.npz')
    keys=z['keys'];cuts=z['cuts']
    masks={c:np.load(base/'fits'/f'{n}-{c}-mask.npy')for c in (['twig','klt']if n=='m3ed'else ['klt'])}
    keep=np.logical_or.reduce(list(masks.values()))
    rows=np.split(obs['rows'],obs['cut'][:-1])
    out=np.full((len(keep),6),np.nan)
    for k,i,j in zip(keys,cuts,cuts[1:]):
        if not keep[i:j].any():continue
        row=rows[k//2].astype(float)
        for a,b in [(0,1),(1,0),(1,2),(2,1)]:
            use=(row[:,0]==a)&(row[:,1]==b)&keep[i:j]
            if use.any():out[i:j][use]=probe(n,k+a,k+b,row[use],fb)
    assert np.isfinite(out[keep]).all()
    np.savez_compressed('inputs/'+n+'-cycle',keys=keys,cuts=cuts,features=out,fb=fb,**masks)
    print(n,fb,keep.sum(),out[keep,2:5].mean(0),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(2) as p:list(p.map(run,['m3ed','ponds','sand']))
