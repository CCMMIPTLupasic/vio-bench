from data import *
from offset import Filter,Settings,prior_solver
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
configs={'observer':Settings(response=0.),'smooth':Settings(),'raw':Settings(mode='raw'),'gate':Settings(mode='gate'),'soft':Settings(mode='soft')}
def sequence(n):
    z=archived(n)
    return z[:,[3,5,6,7,8]]
def filter_trace(z,cfg):
    f=Filter(cfg)
    return np.array([[r[0],*f.update(r[0],r[1:])] for r in z])
def replay(a,trace):
    node,solve=vw._node,vw._solve
    times=a['post'][2::2,0]
    assert len(trace)>=len(times)
    np.testing.assert_allclose(trace[:len(times),0],times,atol=1.e-8,rtol=0.)
    mids=.5*(times+a['post'][:-2:2,0])
    def attach(t,q,g,v,f,c,k):
        idx=np.searchsorted(mids,t-1.e-6)
        assert abs(mids[idx]-t)<1.e-6 and abs(trace[idx,0]-times[idx])<1.e-6
        m=node(t,q,g,v,f,c,k)
        m.target=np.linalg.inv(vw._prior(c,k))[:,3]*trace[idx,2]
        return m
    with patch.object(vw,'_node',attach),patch.object(vw,'_solve',lambda n,p:prior_solver(solve,n,p)):
        return e.window({k:a[k] for k in ('stamps','acc','native','at','head','post','gyro','cov','log')},'B0')
def score(n,a,tag,p):
    y=e.score(a,p);k,A=independent(a,p)
    assert k==y['paired'] and abs(y['ape']-A)<1.e-8
    if tag=='observer':e.validate(p,a['live'])
    return dict(route=n,tag=tag,**y,change=100*(y['ape']/e.score(a,a['live'])['ape']-1),closure=np.linalg.norm(p[-1,1:4]-p[0,1:4]))
def run(n,options=configs):
    a=load(n);z=sequence(n);rows=[]
    for tag,cfg in options.items():
        trace=filter_trace(z,cfg)
        p=replay(a,trace);r=score(n,a,tag,p)
        np.savez_compressed(root/'runs'/(n+'-'+tag+'.npz'),p=p,trace=trace)
        print(n,tag,round(r['ape'],4),round(r['change'],2),flush=True)
        rows.append(r)
    return rows
if __name__=='__main__':
    (root/'runs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3) as pool:save('trial.csv',sum(pool.map(run,runs),[]))
