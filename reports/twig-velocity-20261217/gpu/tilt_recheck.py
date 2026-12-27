"""Recheck one candidate frozen after inspecting the 12 clean recordings. No feedback from evaluation to inference."""
from contrast import *
from confirm24 import simulate,CASES
import time
def choose_rotation(a):
    z=prep(a);t=z['t']
    m=parameters('half');half=m.delta(z)
    low=replace(m,high=0.,fast_phase=0.).delta(z)
    obs,b=predict_es(a,z,replace(round_es,span=6.5));g=gate_inputs(a,z)
    w=weights(z,'mild',obs-half,g,b)
    base=half+w[:,None]*(obs-half)
    u,_,valid,_=base_obs(z,8.,1.5)
    up=unit(np.cumsum(u*valid[:,None],axis=0))
    p0=rotate(a['post'],low)[:,1:4];p=rotate(a['post'],base)[:,1:4]
    I=z['I'];J=cum(.5*(I[1:]+I[:-1])*np.diff(t)[:,None])
    i=t.searchsorted(t-4.);da=np.maximum(.001,t-t[i]);db=da[i];dt=.5*(da+db)
    good=valid&(db>3.74)&(da>3.74)
    def dv(x):
        vel=(x-x[i])/da[:,None]
        return dot(up,vel-vel[i])/dt
    x=dv(p-p0);y=dv(J-p0)-9.81
    first=t.searchsorted(t-20.)
    def total(v):
        s=np.r_[0.,np.cumsum(good*v)]
        return s[1:]-s[first]
    N=np.maximum(1.,total(np.ones(len(x))))
    def avg(v):return total(v)/N
    xy=avg(x*y)-avg(x)*avg(y);xx=np.maximum(0.,avg(x*x)-avg(x)**2)
    weight=np.clip((xy+.01**2)/(xx+.01**2),0.,1.)
    return base,low+weight[:,None]*(base-low),weight
def run(a):
    direct,checked,w=choose_rotation(a)
    params=Options(unc=2.)
    t,ok,l,sig,x=quantities(a)
    out=[]
    for tag,d in [('deployed',direct),('support',checked)]:
        y=rotate(a['post'],d)
        o=clipped(observations(a,y))
        h=corrected_history(a,o,params,(t,ok,.5*(x+l),sig,x),source='graph',sigma=np.sqrt(.015**2+np.diff(x)**2),scheme='constant')
        final=aggregate(y,h,4)
        r=evaluate(a,final,tag)
        out.append(dict(**r,weight_mean=np.mean(w),weight_low=np.mean(w<.5)))
    return out
if __name__=='__main__':
    cv2.setNumThreads(1)
    for ds in routes+['city','sand','ponds','rough','grass1','grass2']:
        a=source(root.parent,ds)
        rows=run(a)
        ref=read('tiltmatch-'+ds+'-main.csv')
        for q,k in zip(rows,['deployed','dv-4-20-0.01']):
            r=next(r for r in ref if r['model']==k)
            for col in ['ape','vector10','across10']:
                assert abs(float(r[col])-q[col])<1.e-7
        write('support-'+ds+'.csv',rows)
    print('CONTROL PASSED',flush=True)
    for seed in range(1,64,8):
        if time.time()>1797544900 or (root/'stop').exists():break
        for n in routes:
            a=raw(n,'main')
            rows=[]
            for case in CASES:
                b=observe(simulate(a,n,seed,case));b.update(ds=n,variant='main')
                rows.extend(dict(case=case,seed=seed,**r) for r in run(b))
            write(f'checkdv-{seed}-{n}.csv',rows)
        print(seed,time.time(),flush=True)
    print('FINISHED',flush=True)
