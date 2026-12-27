import numpy as np
from scipy.spatial.transform import Rotation
from native.anchor_stream import Anchor
from native.horizon_scale import HorizonScale

def publish(a,y):
    anchor=Anchor()
    anchor.scale=HorizonScale()
    outrows=[]
    k=0
    for at,head in zip(a['at'],a['head']):
        while k<len(y) and y[k,0]<=at:
            anchor.update(a['native'][k],y[k])
            k+=2
        assert anchor.time==at
        outrows.append(anchor.apply(head[None])[0])
    return np.array(outrows)

def pairs(t, gt):
    idx = t.searchsorted(gt[:, 0])
    a = np.maximum(0, idx - 1)
    b = np.minimum(len(t) - 1, idx)
    j = np.where(abs(t[a] - gt[:, 0]) <= abs(t[b] - gt[:, 0]), a, b)
    dt = abs(t[j] - gt[:, 0])
    order = np.lexsort((np.arange(len(gt)), dt, j))
    i = order[np.r_[True, np.diff(j[order]) > 0]]
    i = i[dt[i] < 0.08]
    return j[i], i

def norm(x):return np.linalg.norm(x,axis=1)

def rms(x):return np.sqrt(np.mean(norm(x)**2))

def align(x, y):
    a = x.mean(0)
    b = y.mean(0)
    U, s, V = np.linalg.svd(np.einsum("ij,ik->jk", x - a, y - b))
    U[:, -1] *= np.sign(np.linalg.det(U @ V))
    return np.einsum("ij,jk->ik", x - a, U @ V) + b

def score(a,p):
    assert np.isfinite(p).all() and (np.diff(p[:,0])>0).all()
    np.testing.assert_array_equal(p[:,0],a['live'][:,0])
    j,i=pairs(p[:,0],a['gt'])
    gt=a['gt'][i,1:4]
    x=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(a['lever'])
    error=align(x,gt)-gt
    res=dict(poses=len(p),paired=len(j),ape=rms(error),p95=np.percentile(norm(error),95))
    t=p[j,0]-p[j[0],0]
    for h in (2,10):
        k=t.searchsorted(t+h)
        s=np.flatnonzero(k<len(t))
        s=s[t[k[s]]-t[s]<h+.3]
        d=gt[k[s]]-gt[s]; e=error[k[s]]-error[s]
        ok=norm(d)>.5
        v=d[ok]/norm(d[ok])[:,None]
        along=(e[ok]*v).sum(1)[:,None]*v
        res.update({f'along{h}':rms(along),f'across{h}':rms(e[ok]-along),f'n{h}':int(ok.sum())})
    return res

def validate(p,ref):
    assert np.isfinite(p).all()
    np.testing.assert_array_equal(p[:,0],ref[:,0])
    pos=np.max(np.linalg.norm(p[:,1:4]-ref[:,1:4],axis=1))
    angle=(Rotation.from_quat(p[:,4:8]).inv()*Rotation.from_quat(ref[:,4:8])).magnitude().max()
    assert pos<1e-6 and angle<1e-6,(pos,angle)
    return pos,angle

def independent(a,p):
    from scipy.spatial.transform import Rotation as R
    gt=a['gt']
    t=p[:,0]
    best={}
    for i,x in enumerate(gt[:,0]):
        j=int(np.searchsorted(t,x))
        j=min((max(j-1,0),min(j,len(t)-1)),key=lambda k:abs(t[k]-x))
        dist=abs(t[j]-x)
        if dist<.08 and (j not in best or dist<best[j][0]):best[j]=dist,i
    ix=sorted(best)
    x=p[ix,1:4]+R.from_quat(p[ix,4:8]).apply(a['lever'])
    y=gt[[best[j][1] for j in ix],1:4]
    x=x-x.mean(0);y=y-y.mean(0)
    rot,_=R.align_vectors(y,x)
    return len(ix),np.sqrt(np.mean(np.sum((rot.apply(x)-y)**2,axis=1)))

