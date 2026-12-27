"""Frozen confirmatory protocol. Post-graph disturbances only, no tuning per dataset.
The native graph and motion-bias observations are held fixed. No restored pose can be
used to issue a prediction at an earlier time than its packet.
"""
from finalist import *
from perturb import raw,observe,perturb,cv2
from functools import lru_cache
import sys,time,hashlib
CASES=['patch','drop','noise','drift','acc','vibration','gyro_residual','clock','burst','mixed']
def simulate(a,n,k,case):
    seed=int.from_bytes(hashlib.sha256(f'final-v1-{n}-{case}-{k}'.encode()).digest()[:4],'little')
    if case in CASES[:6]:return perturb(a,case,seed)
    x=a.copy();rng=np.random.default_rng(seed)
    if case in ('mixed','burst'):
        # Intermittent visual support losses, independent of any estimator residual.
        clock=a['native'][:,0];s=a['stamps']
        loc=np.arange(clock[0],clock[-1]+8,8.)+rng.uniform(1.,6.)
        length=rng.uniform(.25,.9,len(loc))
        obs=a['obs'].copy()
        for i,m in a['obs'].items():
            if i>=len(clock):continue
            u=clock[i];j=loc.searchsorted(u,'right')-1
            if j>=0 and u-loc[j]<length[j]:
                obs[i]=m[rng.random(len(m))<.2]
        x['obs']=obs
    if case in ('mixed','gyro_residual'):
        # Synthetic remaining drift after the original camera/gyro calibration.
        bias=unit(rng.normal(size=3))*np.deg2rad(rng.uniform(.003,.025))
        x['rates']=a['rates']+bias
    if case in ('clock','mixed'):
        shift=rng.choice([-1.,1.])*rng.uniform(.003,.015)
        s=a['stamps']
        for field in ('rates','acc'):
            x[field]=np.stack([np.interp(s-shift,s,w) for w in x[field].T],axis=1)
    if case=='mixed':
        x['acc']=x['acc']+unit(rng.normal(size=3))*.08
        x=perturb(x,'patch',seed+1)
    return x
def profiles24(a,save=False):
    rows=[]
    def add(k,y):
        r=evaluate(a,y,k)
        if save:np.savez_compressed(root/'frozen'/f"{a['ds']}-{a['variant']}-{k}.npz",p=publish(a,y),y=y)
        rows.append(r)
    add('current',a['y'])
    y=corrected(a,'half')
    add('vertical',y)
    o=observations(a,y);w=clipped(o)
    c=Options(unc=2.)
    h,_=history(a,w,c,nlag=4)
    add('joint',aggregate(y,h,4))
    add('latest',revise(y,h,0))
    add('step',aggregate(y,h,4,turn=0.))
    add('rot',revise(y,h,0,scale=0.))
    for k,opt,obs in [('fixed',Options(prior='fixed'),o),('isotropic',replace(c,prior='isotropic'),w),
                      ('angle',replace(c,unc=0.),o),('lagged',replace(c,prior='isotropic'),clipped(dict(o,r=prior(a,o['r'],'past')))),
                      ('unbounded',c,o),('shared_bias_off',replace(c,ba=1.e-5,bg=1.e-5),w),
                      ('gyro_factor_off',replace(c,gyro=100.),w)]:
        hh,_=history(a,obs,opt,nlag=4)
        add(k,aggregate(y,hh,4))
    for name,key in [('base_tilt','ref'),('delay','delay')]:
        yy=corrected(a,key)
        hh,_=history(a,clipped(observations(a,yy)),c,nlag=4)
        add(name,aggregate(yy,hh,4))
    return rows
def validation(count,folder='confirm',deadline=1797547000):
    cv2.setNumThreads(1)
    (root/folder).mkdir(exist_ok=True)
    for k in range(count):
        for case in CASES:
            for n in routes:
                for v in ['main','wide']:
                    path=root/folder/f'{case}-{v}-{k:03d}-{n}.csv'
                    if path.exists():continue
                    if time.time()>deadline-30:return
                    t=time.perf_counter();a=observe(simulate(raw(n,v),n,k,case));a.update(ds=n,variant=v)
                    np.testing.assert_allclose(publish(a,a['y']),a['p'],atol=2.e-7,rtol=0.)
                    result=[dict(case=case,rep=k,**r) for r in profiles24(a)]
                    write(path,result)
                    print(path.name,round(time.perf_counter()-t,2),round(result[0]['ape'],3),round(result[2]['ape'],3),flush=True)
def clean():
    rows=[];(root/'frozen').mkdir(exist_ok=True)
    for v in ['main','wide','recentB','wideB','recentA']:
        for n in routes:
            a=load(n,v);q=profiles24(a,save=v in ('main','wide'))
            check=next(r for r in read('nominate.csv') if r['ds']==n and r['variant']==v and r['model']=='half-bounded-mean')
            np.testing.assert_allclose(q[2]['ape'],float(check['ape']),atol=1.e-10,rtol=0.)
            rows.extend(q);write('frozen.csv',rows)
            print(n,v,flush=True)
if __name__=='__main__':
    if len(sys.argv)==1:clean()
    else:validation(int(sys.argv[1]))
