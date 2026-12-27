"""Sensitivity of the post-graph estimator. No use of GT until scoring."""
import sys, csv, inspect, warnings, os, time
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor,as_completed
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'twig-ablation-20261219'))
import experiment as e
from audit import independent
from tools.native_joint.motion_bias import integrate
from tools.native_joint.gyro_tilt import GyroTilt
routes=e.routes[:6]
out=here/'trials'; out.mkdir(exist_ok=True)
clean=here/'inputs';clean.mkdir(exist_ok=True)
SEEDS=[11,23,47]
def write(fn,rows):
    tmp=Path(str(fn)+'.part')
    with tmp.open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
    tmp.replace(fn)
def grid():
    yield ('base',0,0)
    for x in [-20,-10,-5,5,10,20]:yield ('clock',x,0)
    for x in [-.1,-.02,.02,.1]:
        yield ('drift',x,0)
        yield ('locked',x,0)
    for mode,levels in [('gyro',[.1,.5]),('acc',[.05,.25])]:
        for x in levels:
            for seed in SEEDS:yield (mode,x,seed)
# Refit on exactly the archived accepted correspondence blocks. Preserve the
# visual rotation implied by each old residual when replacing raw gyro rotation.
def pair_indices(a):
    t=a['native'][:,0]; xyz=a['native'][:,1:4]
    width=next(w for w in (10,8,6,4,2) if t[w]-t[0]<1.6)
    picked=[];ambiguous=0
    for end,total in a['edges']:
        i=np.arange(end-width,end,2)
        i=i[np.linalg.norm(xyz[i+2]-xyz[i],axis=1)/(t[i+2]-t[i])>.15]
        m=total-len(picked)
        assert 0<=m<=len(i)
        if not m:continue
        if m!=len(i):
            ambiguous+=1
            # One missing track-pair location is unknown. Use mean perturbation
            # over this block for all its remaining rows.
            picked.extend([i]*m)
        else:picked.extend([np.array([j]) for j in i])
    assert len(picked)==len(a['pairs'])
    return picked,ambiguous
def raw(a,ii):
    t=a['native'][:,0]
    start=np.min(ii)
    q=integrate(t[start:],a['stamps'],a['rates'])
    return q[ii+2-start].inv()*q[ii-start]
def residuals(a,b):
    ids,unknown=pair_indices(a)
    ii=np.concatenate(ids)
    delta=raw(a,ii)*raw(b,ii).inv()
    dt=a['native'][ii+2,0]-a['native'][ii,0]
    counts=np.array(list(map(len,ids)))
    old=np.repeat(a['pairs'][:,1:],counts,axis=0)
    update=(R.from_rotvec(old*dt[:,None])*delta).as_rotvec()/dt[:,None]-old
    b['pairs']=a['pairs'].copy()
    b['pairs'][:,1:]+=np.add.reduceat(update,np.r_[0,np.cumsum(counts)[:-1]],axis=0)/counts[:,None]
    return unknown
def trace(a):
    # Recompute the bias estimates with einsum and verify the original BLAS outputs.
    code=inspect.getsource(e.fit_bias).replace('X@z',"np.einsum('ij,j->i',X,z)").replace('X.T @ (w[:, None]*X)',"np.einsum('ij,ik,i->jk',X,X,w)").replace('X.T @ (w*yi)',"np.einsum('ij,i,i->j',X,w,yi)")
    ns={'np':np};exec(code,ns)
    rows=[]
    for end,n in a['edges'][24::10]:
        if n<10:continue
        b=a['pairs'][:n]
        with np.errstate(all='raise'):alt=ns['fit_bias'](b[:,0],b[:,1:])
        val=e.fit_bias(b[:,0],b[:,1:])
        np.testing.assert_allclose(alt,val,atol=1.e-10,rtol=0.)
        rows.append([a['native'][end,0],*val])
    return np.array(rows)
def item(n,case):
    kind,level,seed=case
    return n+'_'+kind+'_'+str(level)+'_'+str(seed)
def save_clean(n,a,pre):
    np.savez(clean/(n+'.npz'),pre=pre,**{k:a[k] for k in ('post','gyro','cov','log','stamps','acc','native','head','at','gt','lever','live')})
def accel(a):
    w=e.vw.VelocityWindow(a['stamps'],a['acc'],observer=True)
    gy=GyroTilt(speed_mps=3.)
    y=[]
    for i,(p,g) in enumerate(zip(a['pre'],a['gyro'])):
        v=gy.advance(p,g[:4],bool(g[4]),w.impulse)
        j=(i-1)//2
        C=a['cov'][j] if i else None
        if C is not None and np.isnan(C).all():C=None
        gain=a['log'][j,1] if i else 1.
        y.extend(w.advance(v,g[:4],bool(g[4]),gain,C))
    return e.publish(a,np.array(y))
def run(n,case):
    kind,x,seed=case
    name=item(n,case)
    if (out/(name+'.csv')).exists():return
    if kind=='acc':
        with np.load(clean/(n+'.npz')) as z:a=dict(z)
    else:a=e.read(n)
    b=a.copy()
    if kind=='clock':b['stamps']=a['stamps']+x*.001
    if kind in ['drift','locked']:
        axis=-a['T'][:3,1]; t=a['native'][:,0]
        signal=np.clip((a['stamps']-t[0])/(t[-1]-t[0]),0,1)*np.deg2rad(x)
        b['rates']=a['rates']+signal[:,None]*axis
    if kind in ['gyro','acc']:
        k='rates' if kind=='gyro' else 'acc'
        z=np.random.default_rng([e.routes.index(n),seed,int(k=='acc')]).standard_normal(a[k].shape)
        b[k]=a[k]+z*(np.deg2rad(x) if k=='rates' else x)
    amb=0;response='';steps=''
    if kind in ['clock','drift','gyro','base']:amb=residuals(a,b)
    if kind=='base':np.testing.assert_allclose(b['pairs'],a['pairs'],atol=1e-12,rtol=0)
    if kind=='acc':
        p=accel(b)
    else:
        pre=[]
        advance=GyroTilt.advance
        def hook(s,pose,*args,**kw):
            pre.append(pose.copy());return advance(s,pose,*args,**kw)
        with warnings.catch_warnings(),patch.object(GyroTilt,'advance',hook):
            warnings.filterwarnings('ignore',category=RuntimeWarning,message='.*encountered in matmul',module='.*motion_bias')
            states=trace(b)
            p,steps,turns=e.stream(b,'B0')
        np.save(out/(name+'-states.npy'),states)
        if kind=='drift':
            ref=np.load(out/(item(n,('base',0,0))+'-states.npy'))
            np.testing.assert_array_equal(states[:,0],ref[:,0])
            prog=(states[-1,0]-t[0])/(t[-1]-t[0])
            response=np.rad2deg(np.dot(states[-1,1:]-ref[-1,1:],axis))/(x*prog)
        if kind=='base':
            e.validate(p,a['live']);b.update(pre=np.asarray(pre))
            e.validate(accel(b),p)
            save_clean(n,b,b['pre'])
    s=e.score(a,p)
    m,v=independent(a,p)
    assert np.isfinite(p).all() and np.isfinite(v) and m==s['paired'] and abs(v-s['ape'])<1e-8
    row=dict(route=n,kind=kind,level=x,seed=seed,**s,updates=steps,ambiguous=amb,ratio=response)
    np.save(out/(name+'.npy'),p)
    write(out/(name+'.csv'),[row])
    print(name,round(v,5),flush=True)
if __name__=='__main__':
    stages=list(grid())
    with ProcessPoolExecutor(max_workers=3) as pool:
        for cases in [stages[:1],stages[1:]]:
            fs={pool.submit(run,n,c):(n,c) for c in cases for n in routes}
            for f in as_completed(fs):
                try:f.result()
                except Exception:
                    import traceback
                    print('Failed',fs[f],flush=True);traceback.print_exc()
            if any(f.exception() for f in fs):raise SystemExit(1)
