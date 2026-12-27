from playback import *
from model import motion,optical,estimate
from pathlib import Path
import csv
dst=Path(__file__).resolve().parent
cache=dst/'cache';cache.mkdir(exist_ok=True)
def prepare(n):
    c=dict(np.load(ROOT/f'cache/{n}.npz'))
    edges=c['poses'][::2,0]
    t=edges[:-1]+np.diff(edges)*.5
    v=np.diff(c['poses'][::2,1:4],axis=0)/np.diff(edges)[:,None]
    fit=dict(np.load(OLD/f'signals/{n}-fit.npz'))
    np.testing.assert_allclose(fit['t'][:len(t)],edges[1:],rtol=0,atol=1.e-7)
    o=optical(edges[1:],fit);np.testing.assert_allclose(o['s'],c['s'],rtol=0,atol=1.e-10)
    z=motion(t,v,c['f'])
    np.testing.assert_allclose(estimate(z,o['h'],'base'),c['b'],atol=1.e-10)
    data=dict(t=t,edges=edges,poses=c['poses'],v=v,f=c['f'],z=z,**o)
    np.savez(cache/f'{n}.npz',**data)
    return data

def replay_cached(a,d,b,s,check=False):
    w=VelocityWindow(a['stamps'],a['acc'],observer=True)
    w.enable_acceleration_gate(.005);w.require_motion=True
    w.gravity.advance=lambda p,*args:p
    rows=[]
    def gate(guard,relaxed,bias,threshold,require_motion):
        if b is None:return relaxed
        return ms_gate(guard,relaxed,bias,threshold,True)
    ms_gate=ms.supported
    with patch.object(MotionScale,'update',lambda self,nodes:0. if b is None else b[j]),patch.object(ms,'supported',gate):
        for i,(u,g) in enumerate(zip(d['poses'],a['gyro'])):
            j=(i-1)//2
            if i%2==1:w.stereo_cue=(0.,s[j])
            C=a['cov'][j] if i else None
            if C is not None and np.isnan(C).all():C=None
            rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
            if check and i and i%2==0 and w.nodes:
                np.testing.assert_allclose(w.nodes[-1].force_mean,d['f'][j],atol=1e-8)
    return e.publish(a,np.array(rows))
def score(n,d,a,name,b,s):
    p=replay_cached(a,d,b,s,name=='base')
    if name=='base':e.validate(p,np.load(OLD/f'paths/{n}-strict.npz')['p'])
    r=e.score(a,p); m,u=independent(a,p)
    assert r['paired']==m and abs(r['ape']-u)<1.e-6
    print(n,name,round(r['ape'],5),flush=True)
    np.savez_compressed(cache/f'{n}-{name}.npz',p=p,b=b if b is not None else [],s=s)
    return dict(route=n,model=name,**r)
def cases(z,h):
    base=estimate(z,h,'base')
    scale=estimate(z,h,'scale')
    beta=estimate(z,h,'beta')
    return {'base':(base,'s'),'constantQ':(estimate(z,h,'scale',k=0),'s'),
        'scale':(scale,'s'),'beta':(beta,'s'),'beta_old':(estimate(z,h,'beta_old'),'s'),
        'local':(base,'cur'),'beta_local':(beta,'cur'),'beta_depth':(beta,'rational'),
        'scale_local':(scale,'cur'),'local_nogate':(None,'cur')}
def route(n):
    d=prepare(n);a=load(n);out=[]
    for name,(b,key) in cases(d['z'],d['h']).items():out.append(score(n,d,a,name,b,d[key]))
    save(str(dst/f'{n}.csv'),out)
    return out
if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(route,cams)),[])
    save('ape.csv',out)
