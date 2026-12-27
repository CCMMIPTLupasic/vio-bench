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
    # Validate incremental tilt using vertical velocity changes and gyro rotation
    # already measured. Estimate constant offsets in a past window. No GT is used.
    p=z['y'][:,1:4];I=z['I'];J=cum(.5*(I[1:]+I[:-1])*np.diff(t)[:,None])
    base=rotate(z['y'],low);trial=rotate(z['y'],baseline)
    p0=base[:,1:4];dp=trial[:,1:4]-p0
    up=unit(np.cumsum(u*valid[:,None],axis=0))
    def fit(change,target,valid,sec,prior):
        c=energy(valid.astype(float),sec);n=np.maximum(c,.001)
        def mean(v):return energy(valid*v,sec)/n
        x,y=change,target
        mx=np.stack([mean(k) for k in x.T],axis=1)
        my=np.stack([mean(k) for k in y.T],axis=1)
        xx=np.maximum(0.,mean(dot(x,x))-dot(mx,mx))
        xy=mean(dot(x,y))-dot(mx,my)
        return np.clip((xy+prior**2)/(xx+prior**2),0.,1.)
    for span in (1.,2.,4.):
        i=t.searchsorted(t-span);j=i[i]
        da=np.maximum(.001,t-t[i]);db=da[i]
        dt=.5*(da+db)
        good=valid&(db>span-.26)&(da>span-.26)
        def dv(x):
            vel=(x-x[i])/da[:,None]
            return vel-vel[i]
        change=dot(up,dv(dp))[:,None]/dt[:,None]
        target=(dot(up,dv(J-p0))/dt-9.81)[:,None]
        # Angular innovation is independent of positions. Project onto roll and pitch.
        dr=(q[i].inv()*q).as_rotvec()
        dr-=dot(dr,up)[:,None]*up
        target_angle=(dr-(low-low[i]))/da[:,None];change_angle=(delta-delta[i])/da[:,None]
        for sec in (6.,20.):
            for floor in (.01,.04,.12):
                wa=fit(change_angle,target_angle,good,sec,floor/10.)
                wv=fit(change,target,good,sec,floor)
                for tag,gate in [('angle',wa),('dv',wv),('max',np.maximum(wa,wv)),('min',np.minimum(wa,wv))]:
                    limit(f'{tag}-{span:g}-{sec:g}-{floor:g}',gate)
    return out
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in routes+['city','sand','ponds','rough','grass1','grass2']:
        for v in (['main','wide'] if n in routes else ['main']):
            if v=='main':a=source(root.parent,n)
            else:
                a=observe(raw(n,v));a.update(ds=n,variant=v)
            rows=process(a);write('tiltmatch-'+n+'-'+v+'.csv',rows)
            print(n,v,[(r['model'],round(float(r['ape']),3),round(float(r['across10']),3)) for r in rows[:8]],flush=True)
    print('FINISHED',flush=True)
