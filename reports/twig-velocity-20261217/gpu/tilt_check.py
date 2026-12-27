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
    add('gyro_only',zero,0.)
    add('slow',low)
    add('fast',half-low)
    add('no_trend',low+phase)
    add('no_phase',low+high)
    add('no_observer',half,0.)
    add('observer_only',obs,0.)
    add('transport_only',phase,0.)
    add('low_only',low,0.)
    add('old_tilt',(R.from_quat(a['y'][:,4:])*R.from_quat(a['post'][:,4:]).inv()).as_rotvec(),0.)
    # Smooth gains and correct for drift only when visual/gyro estimates support it.
    u,v,valid,s=base_obs(z,5.,1.5)
    rel=np.cross(v,u);p=z['y'][:,1:4]
    sv=base_obs(z,2.,.8)[3]
    fast=half-low
    for span in (2.,5.,8.):
        a1,a2,ok1,_=base_obs(z,span,.8 if span==2 else 1.5)
        drift=np.cross(a2,a1)
        # When pose errors dominate, the frame difference provides matching tilt evidence.
        mix=norm(drift)**2/(norm(drift)**2+norm(fast)**2+.002**2)
        add('ratio'+str(span),low+mix[:,None]*fast)
        align_w=np.clip(dot(drift,fast)/(dot(fast,fast)+.002**2),0.,1.)
        add('agree'+str(span),low+align_w[:,None]*fast)
    # Continuous reduction with motion, measured at 5s, avoids a hard threshold.
    for factor in (.25,.5,.75):
        add('blend'+str(factor),low+factor*fast)
    for v0 in (2.,4.,6.,8.):
        add('speed'+str(v0),low+(sv**4/(v0**4+sv**4))[:,None]*fast)
    # Make the low-frequency correction reduce as usable visual motion accumulates.
    for v0 in (1.,1.5,2.,2.5):
        add('lower'+str(v0),low*((1.+(s/3.)**4)/(1.+(s/v0)**4))[:,None]+fast)
    return out
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in routes+['city','sand','ponds','rough','grass1','grass2']:
        for v in (['main','wide'] if n in routes else ['main']):
            if v=='main':a=source(root.parent,n)
            else:
                a=observe(raw(n,v));a.update(ds=n,variant=v)
            rows=process(a);write('tiltcheck-'+n+'-'+v+'.csv',rows)
            print(n,v,[(r['model'],round(float(r['ape']),3),round(float(r['across10']),3)) for r in rows[:8]],flush=True)
    print('FINISHED',flush=True)
