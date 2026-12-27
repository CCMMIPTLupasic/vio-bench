"""Use acceleration cues only to release the conservative visual dead band."""
from inertial import _Consensus
from fusion import *
from dataclasses import replace
def evidence(f,paired=True):
    cfg=Guard(paired=paired)
    guarded=dual(f['t'],f,cfg)
    free=dual(f['t'],f,replace(cfg,band=0.))
    return np.column_stack([guarded[:,0],guarded[:,2],free[:,2]])
def combine(safe,free,imu,mode='guide'):
    # Bayesian scale is shrunk by the zero-motion prior. Agreement can release
    # a limited amount of optical correction, never beyond its own estimate.
    if mode=='guard':return safe
    if mode=='unlocked':return free
    if mode=='sum':return float(np.clip(safe+imu,-.1,.1))
    if mode=='inertial':return imu
    if mode=='max':return imu if abs(imu)>abs(safe) else safe
    if mode=='confirm':return safe if safe*imu>0 else 0.
    if mode=='gate':return free if free*imu>0 else safe
    if mode not in ('guide','veto','guide5','guide20','plus','soft'):raise ValueError(mode)
    k={'guide5':5.,'guide20':20.}.get(mode,10.)
    if imu*free<=0.:
        return 0. if mode=='veto' else safe
    if mode=='soft':
        w=imu**2/(imu**2+.005**2)
        return safe+w*(free-safe)
    val=np.sign(free)*max(abs(safe),min(abs(free),k*abs(imu)))
    if mode=='plus':val=np.sign(free)*max(abs(val),min(.10,abs(imu)))
    return val
def calc(a,z,mode):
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
        m.cue=z[idx,1:3]
        return m
    def adjust(nodes,pairs):
        bias=unit.update(nodes)
        state.append([nodes[-1].time,bias,unit.info,unit.rhs,*nodes[-1].cue,combine(*nodes[-1].cue,bias,mode)])
        for n in nodes:n.target=n.rhs_scale*combine(*n.cue,bias,mode)
        return prior_solver(solve,nodes,pairs)
    with patch.object(vw,'_node',make),patch.object(vw,'_solve',adjust):
        v=e.window({k:a[k] for k in ('stamps','acc','native','at','head','post','gyro','cov','log')},'B0')
    return v,np.array(state)
def test_hybrid(n):
    a=load(n);f=dict(np.load(folder/(n+'-fit.npz')))
    z=evidence(f);rows=[]
    for mode in ('guard','guide','veto','guide5','guide20','soft','gate','unlocked','sum','max','confirm','plus'):
        p,s=calc(a,z,mode)
        r=score(n,a,mode,p);rows.append(r)
        np.savez_compressed('paths/'+n+'-mix-'+mode+'.npz',p=p,s=s)
        print(n,mode,*[round(r[key],4) for key in ('ape','change','along10','across10')],flush=True)
    save('hybrid-'+n+'.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(test_hybrid,sys.argv[1:] or routes))
