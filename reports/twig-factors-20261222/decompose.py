"""Kinematic attribution in the actual estimated trajectory, reference only for diagnosis."""
from reproduce import *
from signals import save,Replay
from scipy.spatial.transform import Rotation as R,Slerp
from transport import velocity,norm,rms

def parts(a,path):
    t=path[:,0];gt=a['gt']
    valid=(t>=gt[0,0])&(t<=gt[-1,0])
    t=t[valid];path=path[valid]
    q=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t)
    P=np.column_stack([np.interp(t,gt[:,0],c) for c in gt[:,1:4].T])
    B=R.from_quat(path[:,4:])
    obs=velocity(path);truth=q[:-1].inv().apply(np.diff(P,axis=0))
    deficit=obs-truth
    d=np.sum(deficit*truth,1)/np.maximum(np.sum(truth**2,1),1.e-16)
    along=truth*d[:,None];cross=deficit-along
    def sums(x,k):
        y=np.vstack([np.zeros((1,3)),B[:-1].apply(x).cumsum(0)])
        return (q[:-k]*B[:-k].inv()).apply(y[k:]-y[:-k])
    out=[]
    for k in (1,2,5,10,20,40,80,160,320):
        if k>=len(t):break
        ref=P[k:]-P[:-k];u=sums(truth,k)-ref;v=sums(along,k);w=sums(cross,k)
        err=sums(obs,k)-ref
        np.testing.assert_allclose(err,u+v+w,atol=1.e-8)
        f=lambda x:rms(norm(x))
        part=lambda x:100*(err*x).sum()/(err*err).sum()
        out.append(dict(frames=k,sec=np.median(t[k:]-t[:-k]),samples=len(err),total=f(err),attitude=f(u),parallel=f(v),orthogonal=f(w),body=f(v+w),
                        share_angle=part(u),share_along=part(v),share_across=part(w),cross_energy=(np.square(err)-u*u-v*v-w*w).sum()/np.square(err).sum()))
    return out
if __name__=='__main__':
    rows=[]
    for n in FOUR+SPOT+NEW:
        if n in NEW and not Path(f'held/{n}.csv').exists():continue
        a=observations(n)
        def record(tag,path,seed=421):
            rows.extend([dict(route=n,model=tag,seed=seed,**k)for k in parts(a,path)])
        if n in FOUR:
            assert np.all(a['lever']==0)
            rep=Replay(n);rep.evaluate('base')
            for seed,path in rep.paths['base'].items():record('twig',path,seed)
        for online in (False,True):record('online' if online else 'raw',stored(n,online)['base'])
    save('decomposition.csv',rows)
    for r in rows:
        if r['frames']==80 and r['seed']==421:print(r['route'],r['model'],np.round([r[k]for k in ('total','share_angle','share_along','share_across')],2))
