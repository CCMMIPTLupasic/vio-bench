"""Diagnostic use of independent sparse LiDAR depths. Compare on shared step support."""
from diagnose import *
from summary import read
def test(n):
    D,K,T,C,t,obs=setup(n)
    G,pos,up,good=reference(n,t)
    cam=G*C;pos=pos+G.apply(T[:3,3])
    source=np.load('inputs/'+n+'-lidar.npz')['rows']
    bounds=next(r for r in read('substitution') if r['route']==n)
    lo,hi=float(bounds['start']),float(bounds['end'])
    inc=np.rad2deg(np.einsum('ij,j->i',(G[1:]*G[:-1].inv()).as_rotvec(),up))
    rows=[]
    for v in np.split(source,np.flatnonzero(np.any(np.diff(source[:,:2],axis=0)!=0,axis=1))+1):
        i,j=v[0,:2].astype(int);k=min(i,j)
        if not (good[i] and good[j]) or len(v)<20:continue
        U=camera_rotation(t[k],t[k+1],D['stamps'],D['rates'],T)
        if U is None:continue
        rec=dict(route=n,step=k,start=t[k],turn=int(lo<=t[k]<hi),forward=int(i<j),true=inc[k],count=len(v),dt=abs(v[0,-1]))
        for tag,l in [('stereo',6),('lidar',7)]:
            p=v[:,:7].copy();p[:,6]=v[:,l]/FB[n]
            est=measure(p,U if i<j else U.T,i<j,K,C,FB[n])
            rec[tag]=np.rad2deg((G[k]*est*G[k+1].inv()).as_rotvec()@up) if est is not None else np.nan
            err,top,_=parts(p,K,cam[j].inv()*cam[i],cam[j].inv().apply(pos[i]-pos[j]))
            for label,mask in [('all',np.ones(len(p),bool)),('large',top),('small',~top)]:
                rec[tag+'_'+label]=np.median(err[mask,4])
                rec[tag+'_'+label+'_cross']=np.median(err[mask,3])
        rows.append(rec)
    summary=[]
    for typ,ok in [('turn',lambda r:r['turn']),('full',lambda r:True),('sync',lambda r:r['dt']<.01)]:
        sub=[r for r in rows if ok(r)]
        common=[r for r in sub if np.isfinite(r['stereo']+r['lidar'])]
        if not common:continue
        a={k:np.asarray([r[k] for r in common]) for k in common[0]}
        r=dict(route=n,part=typ,total=len(sub),common=len(common),frames=len(np.unique(a['step'])),true=a['true'].sum())
        for tag in ['stereo','lidar']:
            x=a[tag]
            r[tag+'_sum']=x.sum()
            r[tag+'_mae']=np.mean(abs(x))
            r[tag+'_gain']=np.sum(a['true']*x)/np.sum(a['true']**2)
            for group in ['all','large','small']:
                r[tag+'_'+group]=np.median(a[tag+'_'+group])
                r[tag+'_'+group+'_cross']=np.median(a[tag+'_'+group+'_cross'])
        print(n,typ,len(common),np.round([r[k] for k in ('true','stereo_sum','lidar_sum','stereo_mae','lidar_mae','stereo_all','lidar_all','stereo_large','lidar_large')],4),flush=True)
        summary.append(r)
    return rows,summary
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        a,b=zip(*pool.map(test,['sand','ponds','m3ed','city']))
        save('lidar.csv',sum(a,[]));save('lidar_summary.csv',sum(b,[]))
