"""Diagnostic replacement of lengths or directions at common, disjoint chord endpoints."""
from extended import *
from scipy.spatial.transform import Rotation
def cmp(n,a,p,label):
    j,i=e.pairs(p[:,0],a['gt']);g=a['gt'][i,1:4];t=p[j,0]-p[j[0],0]
    x=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(a['lever'])
    v=e.align(x,g)
    rows=[]
    for h in (1.,2.,5.,10.):
        for offset in range(10):
            # One point per approximately h seconds. Drop repeated nearest samples.
            query=np.arange(offset*h/10.,t[-1],h)
            right=np.minimum(len(t)-1,t.searchsorted(query));left=np.maximum(0,right-1)
            ids=np.unique(np.where(abs(t[right]-query)<abs(t[left]-query),right,left))
            gt=g[ids];d=np.diff(gt,axis=0);q=np.diff(v[ids],axis=0)
            l=e.norm(q);r=e.norm(d)
            valid=(l>.10)&(r>.10)
            gt_len=q.copy();gt_dir=q.copy()
            gt_len[valid]*=(r[valid]/l[valid])[:,None]
            gt_dir[valid]=d[valid]*(l[valid]/r[valid])[:,None]
            def ape(steps):
                est=np.vstack((np.zeros((1,3)),steps.cumsum(0)))
                return e.rms(e.align(est,gt)-gt)
            rows.append(dict(route=n,tag=label,h=h,offset=offset,segments=len(d),used=int(valid.sum()),ref_m=r.sum(),est_m=l.sum(),abs_length_m=abs(l-r).sum(),est=ape(q),exact_length=ape(gt_len),exact_direction=ape(gt_dir),all=ape(np.where(valid[:,None],d,q))))
    return rows
if __name__=='__main__':
    rows=[]
    for n in routes:
        a=load(n)
        for tag,p in [('base',a['live']),('guard',np.load('paths/'+n+'-release-extended20.npz')['p'])]:
            r=cmp(n,a,p,tag);rows.extend(r)
            m=[v for v in r if v['h']==2.]
            print(n,tag,np.median([[v[k] for k in ('ref_m','est_m','est','exact_length','exact_direction','all')] for v in m],0).round(3))
    save('breakdown.csv',rows)
