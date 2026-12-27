from robustness import *
from analyze import read,matrix,col
def controls(a,edges,z):
    w=get_weights(edges,z)
    vis=w.copy();vis[:,2:]=1
    # Change only the mapping into the fractional distance prior.
    lengths=np.linalg.norm(np.diff(a['poses'][::2,1:4],axis=0),axis=1)
    rel=z.copy();rel[:,:,1]/=np.hypot(lengths,.05)[:,None]
    rw=get_weights(edges,rel)
    count=z.copy()
    count[:,:,:2]=1/np.sqrt(np.maximum(z[:,:,4:5],1))
    cw=get_weights(edges,count);cw[:,2:]=1
    corr={'counts':cw,'fraction':rw,'fraction_visual':np.column_stack([rw[:,:2],np.ones_like(w[:,2:])]),
          'relax_visual':np.minimum(vis,1.),'boost_visual':np.maximum(vis,1.),
          'constant_visual':np.broadcast_to(vis.mean(0),w.shape),
          'constant':np.broadcast_to(w.mean(0),w.shape)}
    for k in range(1,11):
        corr[f'shift{k}']=np.roll(w,round(k*len(w)/11),axis=0)
    return corr
def diagnostic(n,a,ref,edges,z):
    gt=ref['gt'];q=a['poses'][::2]
    gpos=np.stack([np.interp(edges,gt[:,0],v) for v in gt[:,1:4].T],1)
    dx=np.diff(q[:,1:4]+Rotation.from_quat(q[:,4:8]).apply(ref['lever']),axis=0)
    length=np.linalg.norm(np.diff(gpos,axis=0),axis=1)
    err=abs(np.linalg.norm(dx,axis=1)-length)
    ok=(edges[:-1]>=gt[0,0])&(edges[1:]<=gt[-1,0])
    sig=signal(edges,z)
    records=[]
    for i,channel in enumerate(('vR','vT','gyro','acc')):
        u=sig[:,i]
        for kind in ('all','moving'):
            mask=ok&np.isfinite(u)
            if kind=='moving':mask&=(length/np.diff(edges)>.5)
            v=u[mask];out=err[mask];speed=length[mask]/np.diff(edges)[mask]
            a1,a3=np.quantile(v,[.25,.75])
            low=np.median(out[v<=a1]);high=np.median(out[v>=a3])
            # Remove between-speed differences via within-bin rank centering.
            from scipy.stats import rankdata
            groups=np.array_split(np.argsort(speed),5)
            ranks=[np.concatenate([(rankdata(x[k])-.5)/len(k)-.5 for k in groups]) for x in (v,out)]
            records.append(dict(route=n,channel=channel,subset=kind,count=len(out),low=low,high=high,
                    rho=spearmanr(v,out).statistic,matched=np.corrcoef(*ranks)[0,1]))
    return records
def check(n):
    a=dict(np.load('data/'+n+'.npz'));ref=dict(np.load('data/'+n+'-eval.npz'))
    f=np.load('features/'+n+'.npz');edges,z=f['edges'],f['z']
    metrics=diagnostic(n,a,ref,edges,z)
    out=[evaluate(a,ref,n,name,edges,w) for name,w in controls(a,edges,z).items()]
    print(n,[(r['model'],round(r['pct'],3)) for r in out[:7]],flush=True)
    return out,metrics
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        a,b=zip(*pool.map(check,ROUTES))
    save('controls.csv',sum(a,[]));save('diagnostic.csv',sum(b,[]))
