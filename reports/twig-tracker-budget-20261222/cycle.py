"""Cross-camera diagnostics. The veto never uses ground truth."""
from probe import *
from match import norm
def subsets(F):
    valid=(F[:,2:5]>0).all(1)
    mismatch=norm(F[:,:2])
    return {'agree':valid&(mismatch<=1.),'conflict':valid&(mismatch>1.),'missing':~valid}
def check(n,c):
    g=Geometry(n)
    z=np.load('inputs/'+n+'-cycle.npz')
    r=np.load('inputs/'+n+'-obs.npz')
    rows=np.split(r['rows'],r['cut'][:-1])
    F=z['features'];mask=z[c]
    result=[]
    for k,i,j in zip(z['keys'],z['cuts'],z['cuts'][1:]):
        if not mask[i:j].any():continue
        obs=rows[k//2][mask[i:j]].astype(float)
        f=F[i:j][mask[i:j]]
        ix,J,e,normal,total=g.corrections(k,obs)
        error=e+(normal*f[ix,:2]).sum(1)
        result.append(np.column_stack([f[ix],abs(e),abs(error),norm(total-e[:,None]*normal)]))
    out=[]
    values=np.vstack(result)
    for name,use in subsets(values).items():
        e,r,d=values[use,6:].T
        out.append(dict(route=n,branch=c,group=name,N=len(e),cross_mae=e.mean(),cross1=(e>1).mean(),
            cross_med=np.median(e),via_cross=r.mean(),via_better=(r<e).mean(),along_med=np.median(d),along3=(d>3).mean()))
    return out

def replay(item):
    n,c,m=item
    rng=np.random.default_rng(int(m[4:])) if m.startswith('rand') else None
    engine=joint_packet if c=='twig' else local
    z=np.load('inputs/'+n+'-cycle.npz')
    obs=np.load('inputs/'+n+'-obs.npz')
    t=obs['t']
    spans=dict(zip(z['keys'],zip(z['cuts'][:-1],z['cuts'][1:])))
    F=z['features']
    step=engine.JointStepper.step
    support=engine._support
    counters=[0,0,0,0]
    def injected(self,p,gyro,r):
        k=np.argmin(abs(t-p[0,0]));assert abs(t[k]-p[0,0])<1e-8
        def veto(rat,px,epi,noise):
            keep,count=support(rat,px,epi,noise)
            if count<noise.min_tracks:return keep,count
            i,j=spans[k];f=F[i:j]
            assert len(f)==len(keep)
            counters[0]+=count
            counters[1]+=np.sum(keep&~np.isfinite(f[:,0]))
            skip=subsets(f)['conflict']
            if m=='verified':skip=~subsets(f)['agree']&np.isfinite(f[:,0])
            if rng is not None:
                for a,b in ((0,1),(1,0),(1,2),(2,1)):
                    pool=keep&(r[:,0]==a)&(r[:,1]==b)&(f[:,2:5]>0).all(1)
                    if skip[pool].any():skip[pool]=rng.permutation(skip[pool])
            updated=keep&~skip
            if updated.sum()<noise.min_tracks:
                counters[3]+=1
                return keep,count
            counters[2]+=count-updated.sum()
            return updated,int(updated.sum())
        with patch.object(engine,'_support',veto):return step(self,p,gyro,r)
    with patch.object(engine.JointStepper,'step',injected):task((n,m,c))
    row=next(csv.DictReader(open(f'ct/{n}-{c}-{m}.csv')))
    row.pop('seconds',None)
    base=next(csv.DictReader(open(f'ct/{n}-{c}-base.csv')))
    assert base['paired']==row['paired']and base['poses']==row['poses']
    row['pct']=100*(float(row['ape'])/float(base['ape'])-1)
    row.update(dict(zip(('original','no_measurement','removed','fallback_packets'),counters)))
    return row
if __name__=='__main__':
    save('closure',[row for n,c in groups for row in check(n,c)])
    with ProcessPoolExecutor(3) as p:save('cycle',list(p.map(replay,[(n,c,m)for m in ('veto','verified')for n,c in groups])))
