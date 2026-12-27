"""Where does timing enter the translational estimate? Differential test on fixed paired depths."""
from signals import *
from translation import solve
from clock_model import prefix,at,retime
from scipy.stats import spearmanr
def measured(a,tau,reference=None):
    t=a['t'];s=a['stamps'];w=a['rates']
    st,r,_=retime(t,s,w,a['acc'],tau)
    q=at(t,st,r,prefix(st,r))
    return q[:-1].inv()*q[1:]
def translations(a,g):
    T=a['T'];C=T[:3,:3]
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    out=[]
    for i,r in enumerate(g.as_matrix()):
        q=solve(obs[i//2],a['K'],C.T@r@C,i%2,i%2+1)
        if q is None:out.append(np.full(3,np.nan))
        else:out.append(C@q+T[:3,3]-r@T[:3,3])
    return np.array(out)
def rms(x):return np.mean(x*x)**.5
def norm(x):return np.linalg.norm(x,axis=1)
def integrate(b,d):
    r=b.copy()
    r[1:,1:4]=r[0,1:4]+np.cumsum(R.from_quat(b[:-1,4:]).apply(d),axis=0)
    return r
def velocity(p):
    return R.from_quat(p[:-1,4:]).inv().apply(np.diff(p[:,1:4],axis=0))
def convert(a,b,m):
    delta=np.zeros_like(a);delta[m]=b[m]-a[m]
    return delta
def run_one(n):
    a=data(n);t=a['t']
    tau=np.load('clocks/'+n+'.npz')['pnp'][:,0]
    g=measured(a,tau*0);new=measured(a,tau)
    base=translations(a,g);shift=translations(a,new)
    m=np.isfinite(base+shift).all(1)&np.load(f'signals/{n}.npz')['ok']
    diff=convert(base,shift,m)
    turn=(g*new.inv()).magnitude()
    ok=m&(turn>1e-8)
    d=dict(route=n,steps=len(tau),both=m.sum(),changed=(np.isfinite(base[:,0])!=np.isfinite(shift[:,0])).sum(),
           rot_deg=np.rad2deg(rms(turn[m])),shift_mm=rms(norm(diff[m]))*1e3,
           corr=spearmanr(turn[ok],norm(diff[ok])).statistic)
    if n in MOTION:
        p0=np.load('rebuild/'+n+'-base.npz')['init']
        p1=np.load('sensitivity/'+n+'-online.npz')['init']
        np.testing.assert_allclose(base[m],velocity(p0)[m],atol=1.e-6)
        np.testing.assert_allclose(shift[m],velocity(p1)[m],atol=1.e-6)
        gt=a['gt'];F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
        mgt=(t[:-1]>=gt[0,0])&(t[1:]<=gt[-1,0])&m
        q=F(t.clip(gt[0,0],gt[-1,0]))
        gtpos=np.stack([np.interp(t,gt[:,0],p)for p in gt[:,1:4].T],axis=1)
        truth=q[:-1].inv().apply(np.diff(gtpos,axis=0))
        v=truth[mgt];error=base[mgt]-v
        u=unit(v)
        delta=diff[mgt]
        vec=unit(a['T'][:3,2]);along=dot(vec,delta)[:,None]*vec
        for tag,z in [('base',error),('shift',error+delta)]:
            d[tag+'_mm']=rms(norm(z))*1000
            d[tag+'_lat_mm']=rms(norm(z-dot(z,vec)[:,None]*vec))*1000
        d['along_mm']=rms(norm(along))*1000
        d['cross_mm']=rms(norm(delta-along))*1000
        d['beta_oracle']=-np.sum(delta*error)/max(np.sum(delta*delta),1e-14)
    else:
        d.update(base_mm=None,base_lat_mm=None,shift_mm_ref=None,shift_lat_mm=None,along_mm=None,cross_mm=None,beta_oracle=None)
    d['effect_mm']=rms(norm(diff[m]))*1e3
    if n not in MOTION:d.pop('shift_mm_ref');d['shift_mm']=None
    np.savez_compressed('transport/'+n+'.npz',base=base,shift=shift,diff=diff,m=m,turn=turn)
    print(n,d['both'],d['changed'],round(d['effect_mm'],3),d['beta_oracle'],flush=True)
    return d
def on_main(n):
    w=Replay(n,[421]);z=dict(np.load('transport/'+n+'.npz'))
    d=velocity(w.b)
    residual=z['diff']
    parallel=unit(d)*dot(unit(d),residual)[:,None]
    w.evaluate('base')
    for tag,v in [('all',residual),('cross',residual-parallel),('along',parallel),('opposite',-residual)]:
        w.evaluate(tag,integrate(w.b,d+v))
    for r in w.results:r['pct']=100*(r['ape']/w.expected[421]-1)
    return w.results
if __name__=='__main__':
    Path('transport').mkdir(exist_ok=True)
    save('step_geometry.csv',list(map(run_one,ALL+SPOT)))
    save('step_ape.csv',sum(map(on_main,ALL),[]))
