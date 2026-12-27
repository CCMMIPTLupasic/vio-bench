"""Decompose directional errors at a fixed velocity and scale solver. Evaluated on stored graph states."""
from contrast import *
def process(a):
    z=prep(a);t=z['t']
    m=parameters('half');half=m.delta(z);zero=np.zeros_like(half)
    low=replace(m,high=0.,fast_phase=0.).delta(z)
    high=replace(m,fast_phase=0.).delta(z)-low
    phase=replace(m,high=0.).delta(z)-low
    obs,b=predict_es(a,z,replace(round_es,span=6.5));g=gate_inputs(a,z)
    w=weights(z,'mild',obs-half,g,b)
    params=Options(unc=2.)
    t2,ok,l,sig,x=quantities(a)
    out=[]
    def add(tag,rot,coef=None):
        target=rot+w[:,None]*(obs-rot) if coef is None else rot
        y=rotate(a['post'],target)
        o=clipped(observations(a,y))
        h=corrected_history(a,o,params,(t2,ok,.5*(x+l),sig,x),source='graph',sigma=np.sqrt(.015**2+np.diff(x)**2),scheme='constant')
        final=aggregate(y,h,4)
        row=evaluate(a,final,tag)
        out.append(dict(**row,speed=float(np.mean(g[0])),vibration=float(np.mean(g[1])),angle=float(np.rad2deg(np.mean(norm(target)))),dynamic=float(np.mean(w)),fast_deg=float(np.rad2deg(np.mean(norm(high)))),phase_deg=float(np.rad2deg(np.mean(norm(phase)))),slow_deg=float(np.rad2deg(np.mean(norm(low))))))
    add('deployed',half)
    add('slow_alone',low,0.)
    baseline=half+w[:,None]*(obs-half)
    slow=low
    delta=baseline-low
    # Compare the additional change of tilt with gyro-visual disagreement on a past interval.
    # No GT, no data-specific branch and no gating from the direction of motion on the test route.
    u,v,valid,s=base_obs(z,8.,1.5)
    rel=np.cross(v,u);rel[~valid]=0.
    q=R.from_matrix(z['H']);up,_,_,_=base_obs(z,5.,1.5)
    def energy(x,span):
        begin=t.searchsorted(t-span)
        acc=np.r_[0.,np.cumsum(x)]
        return (acc[1:]-acc[begin])/(np.arange(len(t))+1-begin)
    def limit(tag,weight):
        add(tag,low+weight[:,None]*delta,0.)
    for span in (2.,8.,16.):
        old=t.searchsorted(t-span)
        r=(q[old].inv()*q).as_rotvec()
        r-=dot(r,up)[:,None]*up
        for tag,signal in [('pose',r),('rel',rel)]:
            p=energy(dot(signal,signal),span)
            e=energy(dot(delta,delta),span)
            for k in (.0625,.25,1.):
                weight=p/(p+k*e+.0005**2)
                limit(f'{tag}-{span:g}-{k:g}',weight)
    # Bound tilt contribution in metres per second (sin theta ~ theta).
    for seconds in (2.,8.,16.):
        v=g[0]
        acc=energy(dot(delta,delta)*v**2,seconds)
        for rate in (.01,.02,.04,.08):
            limit(f'bound-{seconds:g}-{rate:g}',1./np.sqrt(1.+acc/rate**2))
    # Preserve transient vertical corrections and attenuate slow drift only when
    # a large compensated tilt cannot be explained by integrated angular drift.
    for sec in (2.,5.,8.):
        p=energy(dot(rel,rel),sec)
        for angle in (.0005,.001,.002,.004):
            limit(f'support-{sec:g}-{angle:g}',p/(p+angle**2))
    return out
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in routes+['city','sand','ponds','rough','grass1','grass2']:
        for v in (['main','wide'] if n in routes else ['main']):
            if v=='main':a=source(root.parent,n)
            else:
                a=observe(raw(n,v));a.update(ds=n,variant=v)
            rows=process(a);write('tiltevidence-'+n+'-'+v+'.csv',rows)
            print(n,v,[(r['model'],round(float(r['ape']),3),round(float(r['across10']),3)) for r in rows[:8]],flush=True)
    print('FINISHED',flush=True)
