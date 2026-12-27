"""Estimate the low-frequency residual scale after the optical correction."""
from combined import *
from inertial import _Consensus
from experiment_offset import vw,patch
from offset import prior_solver
from types import SimpleNamespace
def fused(a,z,mode):
    orig=vw._node;solve=vw._solve
    unit=_Consensus()
    state=[];times=a['post'][2::2,0]
    mids=.5*(times+a['post'][:-2:2,0])
    np.testing.assert_allclose(z[:len(times),0],times,atol=1.e-7,rtol=0.)
    def make(t,q,g,v,f,c,k):
        idx=np.searchsorted(mids,t-1.e-6)
        assert abs(mids[idx]-t)<1.e-6
        m=orig(t,q,g,v,f,c,k)
        m.rhs_scale=np.linalg.inv(vw._prior(c,k))[:,3]
        m.mu=z[idx,2] if mode!='imu' else 0.
        m.corrected=SimpleNamespace(time=t,velocity=v*(1+m.mu),force_mean=f)
        return m
    def adjust(nodes,pairs):
        bias=unit.update([n.corrected for n in nodes] if mode in ('residual','stronger') else nodes)
        state.append([nodes[-1].time,bias,unit.info,unit.rhs,nodes[-1].mu])
        for n in nodes:
            if mode=='sense':u=0 if n.mu*bias<0 else n.mu
            elif mode=='filter':u=n.mu if n.mu*bias>0 else 0.
            elif mode=='imu':u=bias
            elif mode=='max':u=n.mu if abs(n.mu)>abs(bias) else bias
            elif mode=='stronger':u=n.mu+unit.rhs/(.10**-2+unit.info)
            elif mode=='dual':u=n.mu
            else:u=n.mu+bias
            n.target=n.rhs_scale*float(np.clip(u,-.10,.10))
        return prior_solver(solve,nodes,pairs)
    with patch.object(vw,'_node',make),patch.object(vw,'_solve',adjust):
        v=e.window({k:a[k] for k in ('stamps','acc','native','at','head','post','gyro','cov','log')},'B0')
    return v,np.array(state)
def test(n):
    a=load(n);rows=[]
    if n in routes:
        f=dict(np.load(folder/(n+'-fit.npz')))
        z=dual(f['t'],f,Guard())
    else:z=np.column_stack([a['post'][2::2,0],np.zeros((len(a['post'])//2,2))])
    for key in (('imu','dual','sum','residual','stronger','max','filter','sense') if n in routes else ('imu','stronger')):
        y,buf=fused(a,z,key)
        if key=='imu':e.validate(y,np.load(root.parent/'twig-scale-20261220/follow'/(n+'-agree.npz'))['p'])
        if key=='dual':e.validate(y,np.load('paths/'+n+'-double-safe.npz')['p'])
        r=score(n,a,key,y)
        np.savez_compressed('paths/'+n+'-joint-'+key+'.npz',p=y,s=buf)
        print(n,key,round(r['ape'],4),round(r['change'],2),flush=True)
        rows.append(r)
    save('fuse-'+n+'.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(test,sys.argv[1:] or e.routes))
