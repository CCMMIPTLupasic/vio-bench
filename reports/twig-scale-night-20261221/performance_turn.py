"""Profile differential cost. Excludes GPU, stereo, KLT extraction and publishing."""
from validate_candidate import *
import gc,platform
strict="--strict" in sys.argv
label="strict" if strict else "candidate"
def run_window(a,D,obs,n,use,cut=None):
    w=VelocityWindow(a['stamps'],a['acc'],observer=True)
    guard=StereoGuard(cams[n][0]) if use else None
    tilt=GyroTilt(speed_mps=3.)
    if use:
        w.enable_acceleration_gate(.005)
        w.require_motion=strict
        turn=TurnConsensus()
        guard.turns=turn.turns
    poses=[];times=[]
    since=time.perf_counter_ns()
    for i,(before,raw,g) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
        if cut is not None and i>cut:break
        j=(i-1)//2
        C=a['cov'][j] if i else None
        if C is not None and np.isnan(C).all():C=None
        if guard and i%2:
            w.stereo_cue=guard.update(obs[j],D['t'][i-1:i+2],D['stamps'],D['rates'],D['T'],D['K'])
        p=tilt.advance(before,g[:4],bool(g[4]),w.impulse)
        if use:
            turn.push(raw)
            p=turn.advance(p,bool(g[4]),w.impulse)
        poses.extend(w.advance(p,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
        if not i%2:
            now=time.perf_counter_ns()
            if i:times.append((now-since)*1.e-6)
            since=now
    return np.array(poses),np.array(times)
def bench(n,rounds):
    a=load(n);D,obs=read(n)
    t=a['post'][:,0];np.testing.assert_allclose(t,D['t'][:len(t)],atol=1.e-7,rtol=0.)
    last=len(t)-1
    ref=np.load(('gated_turn/'+n+'-4.npz') if strict else ('paths/'+n+'-candidate.npz'))['p'];rows=[];valid=[]
    full,_=run_window(a,D,obs,n,True);e.validate(e.publish(a,full),ref)
    for k in (.10,.30,.50,.70,.90):
        cut=2*int(k*last/2);idx=np.searchsorted(D['stamps'],t[cut],side='right')
        aa=dict(a,stamps=a['stamps'][a['stamps']<=t[cut]],acc=a['acc'][a['stamps']<=t[cut]])
        Z=dict(D,rates=D['rates'][:idx],stamps=D['stamps'][:idx],t=D['t'][:cut+1])
        q,_=run_window(aa,Z,obs[:cut//2],n,True,cut)
        pos,angle=e.validate(q,full[:cut+1])
        valid.append(dict(route=n,cut=cut,t=t[cut],pos=pos,angle=angle))
    for rep in range(rounds):
        timing={}
        for use in ((False,True) if rep%2==0 else (True,False)):
            gc.collect()
            q,u=run_window(a,D,obs,n,use)
            e.validate(e.publish(a,q),ref if use else a['live'])
            timing[use]=u
        for i,(x,y) in enumerate(zip(timing[False],timing[True])):
            rows.append(dict(route=n,rep=rep,packet=i,period_ms=1000*(t[2*i+2]-t[2*i]),base_ms=x,total_ms=y,extra_ms=y-x))
    print(time.strftime('%H:%M:%S'),n,len(valid),len(rows),np.percentile([r['extra_ms'] for r in rows],[50,95]).round(2),flush=True)
    return rows,valid
if __name__=='__main__':
    rows=[];valid=[];summary=[]
    for n in list(cams):
        r,v=bench(n,4);rows.extend(r);valid.extend(v)
        ms=np.array([[x[k] for k in ('period_ms','base_ms','total_ms','extra_ms')] for x in r])
        y=dict(route=n,packets=len(r)//4,interval_ms=np.median(ms[:,0]),elapsed_pct=100*(ms[:,2].sum()-ms[:,1].sum())/ms[:,0].sum())
        for j,k in enumerate(('base','total','extra'),1):
            y[k+'_med_ms'],y[k+'_p95_ms']=np.percentile(ms[:,j],[50,95])
        summary.append(y)
    save(label+'-causal.csv',valid);save(label+'-times.csv',rows);save(label+'-times-summary.csv',summary)
