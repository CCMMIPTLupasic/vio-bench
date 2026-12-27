"""Partial continuous replay. Reintegrate optical increments and inertial links, freeze pre graph and bias updates."""
from clocks import *
from reset import reset

def corrected(w,src,tag):
    a=src
    s=a['stamps'];omega=a['rates'];acc=a['acc'];t=w.b[:,0]
    cut=int(a['t'].searchsorted(t[0]))
    assert len(a['t'])-cut==len(t)
    off=tag.split('_')[-1]
    if off=='fixed':tau=np.full(len(t)-1,FIX)
    elif off=='zero':tau=np.zeros(len(t)-1)
    else:
        z=np.load('clocks/'+w.n+'.npz')
        if not cut:tau=z[off][:,0]
        else:
            optical=(np.load('optical/'+w.n+'.npz')['pnp'][:,:3]if off=='pnp'else np.load(f'signals/{w.n}.npz')['vis'])[cut:]
            tau=delay(t,s,omega,optical)[:,0]
    ts,r,f=retime(t,s,omega,acc,tau)
    if tag.startswith('acc_'):
        inc=np.load(OLD/f'result/{w.n}-angles.npz')['base'][cut:]
        gyro=w.ref['gyro'].copy()
    else:
        q=at(t,ts,r,prefix(ts,r))
        base=R.from_rotvec(np.nan_to_num(w.raw))
        g=q[:-1].inv()*q[1:]
        valid=np.isfinite(w.raw).all(1)
        if off=='zero':np.testing.assert_allclose(g.as_rotvec()[valid],w.raw[valid],atol=2.e-7)
        gyro=w.ref['gyro'].copy()
        cum=R.from_quat(gyro[:,:4]);delta=cum[:-1].inv()*cum[1:]
        effective=(g*base.inv()*delta).as_rotvec()
        effective[~valid]=delta.as_rotvec()[~valid]
        gyro[:,:4]=(cum[0]*chain(effective)).as_quat()
        C=R.from_matrix(a['T'][:3,:3])
        U=(C.inv()*g.inv()*C).as_matrix()
        inc=np.full((len(valid),3),np.nan)
        for i in np.flatnonzero(valid):
            x=w.groups[i//2].astype(float);j=i%2
            both=[x[(x[:,0]==l)&(x[:,1]==h)]for l,h in [(j,j+1),(j+1,j)]]
            v=oriented(U[i],both,a['K'],C,a['fb'])
            if v is not None:inc[i]=v.as_rotvec()
    if tag.startswith('gyro_'):ts=s;f=acc
    old=w.a;u=dict(stamps=ts,acc=f,gyro=gyro)
    b=poses(dict(w.ref,**u),inc,RobustTurn(rate_correction=gain()))[0]
    if off=='zero':np.testing.assert_allclose(b,w.b,atol=2e-6)
    return b,dict(old,**u)
def evaluate_one(n):
    w=Replay(n);src=data(n)
    w.evaluate('base');orig=w.a
    for tag in ('zero','fixed','pnp','klt','gyro_pnp','acc_pnp'):
        path=Path(f'retimed/{n}-{tag}.npz')
        if not path.exists():
            b,a=corrected(w,src,tag)
            np.savez_compressed(path,poses=b,**{k:a[k]for k in ('stamps','acc','gyro')})
        a=dict(np.load(path))
        w.a=dict(orig,**a)
        w.evaluate(tag,a['poses'])
        if tag=='zero':
            for seed in w.w:np.testing.assert_allclose(w.paths[tag][seed],w.paths['base'][seed],atol=5.e-6)
        w.a=orig
    for r in w.results:r['pct']=100*(r['ape']/w.expected[r['seed']]-1)
    save('retimed/'+n+'.csv',w.results)
    return w.results
if __name__=='__main__':
    Path('retimed').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:save('retimed.csv',sum(pool.map(evaluate_one,ALL),[]))
