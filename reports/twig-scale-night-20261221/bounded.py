"""Explore lifting only the stereo component of the displacement limit."""
from hybrid import *
from contextlib import contextmanager
import inspect
@contextmanager
def caplimit(cap):
    # This first diagnostic varies both constraints, including the IMU solve.
    replace1=inspect.getsource(vw._Step.revise)
    replace2=inspect.getsource(vw.VelocityWindow.advance)
    import textwrap
    def alter(src,name):
        env=vars(vw).copy()
        assert '-.1, .1' in src
        exec(textwrap.dedent(src.replace('-.1, .1',f'{-cap}, {cap}')),env)
        return env[name]
    with patch.object(vw._Step,'revise',alter(replace1,'revise')),patch.object(vw.VelocityWindow,'advance',alter(replace2,'advance')):
        yield
def get_cues(t,data,cap,band,curved=False):
    a=Estimate(Tune(band=band,paired=True))
    b=Estimate(Tune(band=band,paired=True))
    def amount(r):
        delta,_,noise,h,_=r
        if not np.isfinite(delta):return 0.
        frac=-np.sign(delta)*max(0.,abs(delta)-noise)*np.clip(h,0.,.4)
        if curved:frac=frac/max(.5,1.-frac)
        return min(cap,max(-cap,frac))
    vals=[]
    for stamp,m,n in zip(t,data['all'],data['pixel6']):
        u=amount(a.update(stamp,m));v=amount(b.update(stamp,n))
        vals.append(np.sign(u)*min(abs(u),abs(v)) if u*v>0 else 0.)
    return np.array(vals)
def run_limit(n):
    rows=[];f=dict(np.load(folder/(n+'-fit.npz')))
    a=load(n);t=f['t']
    for cap,curve in ((.10,False),(.15,False),(.20,False),(.25,False),(.20,True),(.25,True)):
        cue=np.c_[t,get_cues(t,f,cap,.30,curve),get_cues(t,f,cap,0.,curve)]
        for label in ('no','soft'):
            c=cue if label=='soft' else np.c_[t,t*0,t*0]
            key=label+'-'+str(cap)+'-'+str(int(curve))
            with caplimit(cap):p,s=calc(a,c,'soft')
            if cap==.10 and not curve:
                target=a['live'] if label=='no' else np.load('paths/'+n+'-mix-soft.npz')['p']
                e.validate(p,target)
            r=score(n,a,key,p);r.update(cap=cap,nonlinear=int(curve),active=label,clip_pct=100*(abs(s[:,-1])>=cap-.00001).mean())
            rows.append(r);np.savez_compressed('paths/'+n+'-cap-'+key+'.npz',p=p,s=s)
            print(n,key,round(r['ape'],4),round(r['change'],2),flush=True)
    save('cap-'+n+'.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(run_limit,sys.argv[1:] or routes))
