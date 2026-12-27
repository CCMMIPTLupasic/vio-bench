"""Cross-fitted predictions change only relative information in the local 3 s solver."""
from check_innovation import *
from fit_conditional import P, routes, read, dataset
import inspect
out=P/'paths';out.mkdir(exist_ok=True)
original_node=vw._node
def pair_factory(weight):
    old=inspect.getsource(vw._pair)
    needle='    W = J.T.copy()'
    assert old.count(needle)==1
    change=needle+'''
    wr,wv=weight(right.time)
    W[:, :3] *= wr
    W[:, 3:] *= wv'''
    env=dict(vars(vw),weight=weight)
    exec(old.replace(needle,change),env)
    return env['_pair']
def relative(n,task,tag='all',hold='route',kind='T',local=False):
    a=np.load(P/(task+'-pred.npz'))
    pre=f'{hold}_{n}_{kind}_';s=a[pre+tag]
    base=a[pre+'flat']
    if local:
        t=dataset(n)['t']
        base=np.array([np.median(s[t.searchsorted(ti-6.):i]) if i else s[0] for i,ti in enumerate(t)])
    if task in ('KLT','gyro_hf','acc_hf'):
        return np.r_[0.,(s-base)[:-1]]
    return s-base
def rules(n):
    one=np.ones(len(dataset(n)['t']));unit=np.stack([one]*3,1)
    def rule(r=None,v=None,vis=None,exponent=2):
        return np.column_stack([np.exp(np.clip(-exponent*u,-np.log(4),np.log(4))) if u is not None else one for u in (r,v,vis)])
    def rel(task,*args,**kw):return relative(n,task,*args,**kw)
    R,V=rel('rotation'),rel('velocity')
    r,v=rel('rotation',local=True),rel('velocity',local=True)
    gh=rel('gyro_hf','vibration',local=True); ah=rel('acc_hf','vibration',local=True)
    kt=rel('KLT',local=True)
    return {'strict':unit,'all':rule(R,V),'motion':rule(rel('rotation','motion'),rel('velocity','motion')),
        'vibration':rule(rel('rotation','vibration'),rel('velocity','vibration')),
        'scene':rule(rel('rotation','scene'),rel('velocity','scene')),
        'rotation':rule(r=R),'velocity':rule(v=V),'motion_v':rule(v=rel('velocity','motion')),
        'local':rule(r,v),'local_v':rule(v=v),'imu_only':rule(gh,ah),
        'visual_only':rule(vis=kt),'separate':rule(gh,ah,kt),
        'family':rule(rel('rotation',hold='family'),rel('velocity',hold='family'))}
def apply(a,d,weights,b,s):
    where={t:i for i,t in enumerate(d['t'])}
    def weight(t):
        return weights[where[t],:2]
    def node(t,q,gyro,velocity,force_mean,covariance,gain):
        u=original_node(t,q,gyro,velocity,force_mean,covariance,gain)
        m=weights[where[t],2]
        if m!=1.:
            u.normal[:4,:4]+=(m-1.)*np.linalg.inv(vw._prior(covariance,gain))
            u.scale_column*=m
        return u
    with patch.object(vw,'_node',node),patch.object(vw,'_pair',pair_factory(weight)):
        return replay_cached(a,d,b,s)
def run_weights(n,models,label):
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);b=estimate(d['z'],d['h'],'base')
    stats=[]
    for name,w in models.items():
        assert np.isfinite(w).all() and w.min()>=.2499 and w.max()<=4.001
        p=apply(a,d,w,b,d['s'])
        if name=='strict':e.validate(p,np.load(OLD/f'paths/{n}-strict.npz')['p'])
        r=e.score(a,p); m,u=independent(a,p)
        assert r['paired']==m and abs(r['ape']-u)<1.e-6
        np.savez_compressed(out/f'{n}-{name}.npz',p=p,w=w)
        print(n,name,round(r['ape'],6),flush=True)
        stats.append(dict(route=n,model=name,**r))
    save(str(out/f'{label}-{n}.csv'),stats)
    return stats
def run_one(n):return run_weights(n,rules(n),'main')
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        outrows=sum(list(pool.map(run_one,routes)),[])
    save('ape.csv',outrows)
