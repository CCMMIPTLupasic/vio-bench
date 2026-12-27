"""GT motion times scalar k. Cauchy pixel loss to avoid domination by a few large errors."""
from residual import *
def optim(A,B,w):
    # residual A-k*B, reported k only for diagnosis
    den=np.sum(B*B,axis=1);num=np.sum(A*B,axis=1)
    k=1.
    for _ in range(1000):
        ww=w/(1+np.sum((A-k*B)**2,axis=1))
        v=np.sum(ww*num)/np.sum(ww*den)
        if abs(k-v)<1.e-9:return v
        k=v
    raise RuntimeError('No convergence')
def one(key):
    a,dep,mask=subset(key,'patch')
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    gt,st,unit,par,z,zs=projections(a,ix,i,j,rays,rgb,p,f,dep)
    sel=mask&(a['count']>=2)&(z>.1)&(zs>.1)&(par>1)&(gt>=0).all(1)&(gt<[640,400]).all(1)
    lk=np.load('inputs/'+key+'-independent.npz')['xy']
    ok=np.isfinite(lk[:,0]);w=2/a['meta']['uncertainty_px']**2
    x=(rgb[j].inv()*rgb[i])[ix].apply(rays(a['src']))
    motion=rgb[j].inv().apply(p[i]-p[j])[ix]
    rows=[]
    for group,use in [('all',sel),('pass',sel&ok),('reject',sel&~ok),('repeated',sel&(depths(key)['stable']>0))]:
        for source,r in [('lidar',dep/FB),('stereo',a['rho'])]:
            for name,xy in {**predictions(a),'ideal':gt,'klt':lk}.items():
                if name=='klt' and group!='pass':continue
                y=rays(xy)
                A=f*(x[:,:2]-x[:,2:]*y[:,:2])
                B=-r[:,None]*f*(motion[:,:2]-motion[:,2:]*y[:,:2])
                k=optim(A[use],B[use],w[use])
                along=signed(xy-gt,unit)[use]
                derr=signed(st-gt,unit)[use]
                rows.append(dict(key=key,group=group,depth=source,tracker=name,N=use.sum(),points=len(np.unique(a['meta']['point_id'][use])),k=k,med=np.median(along),mae=abs(along).mean(),fraction=np.median(along/par[use]),depth_med=np.median(derr),depth_mae=abs(derr).mean(),depth_fraction=np.median(derr/par[use])))
    return rows
if __name__=='__main__':
    rows=one('pathA')+one('pathB');save('attribution',rows)
    for r in rows:
        if r['group']!='repeated':print(*[r[j]for j in ['key','group','depth','tracker','N']],*[round(float(r[j]),3) for j in ('k','med','mae','fraction','depth_mae')])
