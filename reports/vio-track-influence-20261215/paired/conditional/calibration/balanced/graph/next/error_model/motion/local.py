"""Measure the changed portion with a single registration learned before any correction."""
from estimate import *
from scipy.spatial.transform import Rotation
from score import pairs, rms, norm, align

def frame(x,y):
    a=x.mean(0);b=y.mean(0)
    U,s,V=np.linalg.svd(np.einsum('ij,ik->jk',x-a,y-b))
    U[:,-1]*=np.sign(np.linalg.det(U@V))
    Q=U@V
    def transform(v):
        return np.einsum('ij,jk->ik',v-a,Q)+b
    np.testing.assert_allclose(transform(x),align(x,y),atol=1.e-7)
    return transform

def evaluate(mode):
    a=load('winter',mode)
    ref=np.load(folder.parent/('winter-'+mode+'-checked.npz'))
    gate=np.load(folder/('winter-'+mode+'-guard.npz'))
    first=np.flatnonzero(gate['allowed'])[0]
    start,stop=ref['h'][first:first+2,0]
    clock=a['head'][:,0]
    at=a['at']-a['native'][0,0]
    j,i=pairs(clock,a['gt'])
    gt=a['gt'][i,1:4]
    t=clock[j]-clock[0]
    on=np.flatnonzero(at[j]>start)[0]
    off=np.flatnonzero(at[j]>stop)[0]
    pre=on-1
    def antenna(p):
        return p[j,1:4]+Rotation.from_quat(p[j,4:]).apply(a['lever'])
    base=antenna(ref['p']);changed=antenna(gate['p'])
    np.testing.assert_allclose(base[:on],changed[:on],atol=1.e-8,rtol=0.)
    axes=frame(base[:on],gt[:on])
    true=gt[off]-gt[pre]
    window=np.arange(pre,off+1)
    result=[]
    traces=[]
    for name,p in [('checked',base),('guard',changed)]:
        x=axes(p)
        e=x-gt
        local=e-e[pre]
        direction=x[off]-x[pre]
        angle=np.rad2deg(np.arctan2(np.linalg.norm(np.cross(direction,true)),true@direction))
        item=dict(variant=mode,model=name,start=t[pre],stop=t[off],distance=np.linalg.norm(true),
            prefix_rms=rms(e[:on]),local_end=np.linalg.norm(local[off]),local_rms=rms(local[window]),
            angle=angle,shape_rms=rms(align(p[window],gt[window])-gt[window]),tail_rms=rms(e[off:]),
            final=np.linalg.norm(e[-1]),post_rms=rms(e[on:]))
        result.append(item)
        traces.append(np.c_[norm(e),norm(local)])
    np.savez_compressed('winter-'+mode+'-local.npz',t=t,gt=gt-gt[pre],a=traces[0],b=traces[1])
    return result
if __name__=='__main__':
    rows=[r for v in ['main','wide'] for r in evaluate(v)]
    write('local.csv',rows)
    for r in rows:print(*[round(v,5) if not isinstance(v,str) else v for v in r.values()])
