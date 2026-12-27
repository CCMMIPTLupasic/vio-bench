"""Paired robustness screen. Never change recorded native graph states or GT."""
from combine import *
from score import load as raw
from capture import observe
import time,sys,cv2,hashlib
def perturb(a,case,seed):
    rng=np.random.default_rng(seed)
    if case=='clean':return a
    z=a.copy()
    if case in ('drop','drift','noise','patch'):
        z['obs']={}
        for i,arr in sorted(a['obs'].items()):
            r=arr.astype(float)
            if len(r):
                mid=.5*(r[:,2:4]+r[:,4:6])
                if case=='drop':
                    cell=(mid//48.).astype(int)
                    j=np.unique(cell,axis=0,return_inverse=True)[1].ravel()
                    r=r[rng.random(j.max()+1)[j]>.2]
                elif case=='noise':
                    r[:,4:6]+=rng.normal(0.,.25,(len(r),2))
                elif case=='patch':
                    # A moving patch with a coherent false displacement for several steps.
                    if i%20==0 or 'start' not in locals():
                        start=rng.uniform(.4,1.6,2)*a['K'][:2,2]
                        e=rng.normal(size=2);shift=1.5*e/np.linalg.norm(e)
                    inside=norm(mid-start)<100.
                    r[inside,4:6]+=(1.-2.*(r[inside,0]>r[inside,1]))[:,None]*shift
                elif case=='drift':
                    # Additional packet-level depth drift. Calibration stays unchanged.
                    if i%20==0 or 'dg' not in locals():dg=rng.normal(0.,.02)
                    r[:,6]*=np.exp(dg)
            z['obs'][i]=r.astype(arr.dtype)
    elif case in ('acc','vibration'):
        x=a['stamps']-a['stamps'][0]
        if case=='acc':
            bias=unit(rng.normal(size=3))*.1
            z['acc']=a['acc']+bias
        else:
            z['acc']=a['acc']+rng.normal(0.,.8,a['acc'].shape)
    else:raise KeyError(case)
    return z
def prepare(n,v,case,k):
    seed=int.from_bytes(hashlib.sha256(f'{n}-{v}-{case}-{k}'.encode()).digest()[:4],'little')
    a=perturb(raw(n,v),case,seed)
    data=observe(a)
    data.update(ds=n,variant=v)
    np.testing.assert_allclose(publish(data,data['y']),data['p'],atol=2.e-7,rtol=0.)
    return data
def screen(a):
    rows=[];vert=Vertical();met=Metric()
    y=rotate(a['post'],vert.delta(prep(a)))
    p=data(a);q=data(a,y)
    for name,b,r,mode in [('current',a['y'],None,None),('tilt',y,None,None),
        ('metric',a['y'],p,'h'),('both',y,p,'h'),('rot',y,q,'h'),
        ('fixed',y,p,'fixed'),('count',y,p,'count'),('past',y,p,'past'),('usable',y,p,'usable')]:
        if r is not None:
            u=prior(a,r,mode)
            b=scaled(b,scales(u,met.estimate(u)))
        rows.append(evaluate(a,b,name))
    return rows
def run(reps,cases,modes,folder,func=screen,deadline=1797547525):
    cv2.setNumThreads(1)
    (root/folder).mkdir(exist_ok=True)
    for k in range(reps):
        for case in cases:
            for v in modes:
                for n in routes:
                    path=f'{folder}/{case}-{v}-{k:03d}-{n}.csv'
                    if (root/path).exists():continue
                    if time.time()>deadline-20:return
                    t=time.perf_counter()
                    a=prepare(n,v,case,k)
                    rows=[dict(case=case,rep=k,**r) for r in func(a)]
                    write(path,rows)
                    print(path,round(time.perf_counter()-t,2),round(rows[0]['ape'],3),flush=True)
if __name__=='__main__':
    run(24,['drop','noise','patch','acc','vibration','drift'],['main','wide'],'screen')
