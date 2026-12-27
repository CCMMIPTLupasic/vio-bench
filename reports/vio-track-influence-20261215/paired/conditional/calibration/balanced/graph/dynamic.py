from probe import *
from orientation import decompose
def factors(a,x):
    r=Rotation.from_quat(x[:,4:])
    g=Rotation.from_quat(a['gyro'])
    e=g*r.inv()
    epsilon=np.vstack([np.zeros(3),(e[:-1].inv()*e[1:]).as_rotvec()])
    epsilon[~(a['covered'] & np.r_[False,a['covered'][:-1]])]=0.
    t=x[:,0]
    idx=np.maximum(0,t.searchsorted(t-5))
    u=np.r_[0.,np.cumsum(norm(np.diff(x[:,1:4],axis=0)))]
    v=(u-u[idx])/np.maximum(.001,t-t[idx])
    up=prep(a,x)[0]
    up=up/np.maximum(1.e-8,norm(up)[:,None])
    up[0]=r[0].apply(-a['T'][:3,1])
    return epsilon,up,v,np.r_[0.,np.diff(t)]
def rotvar(args,short=1.,long=15.,speed=3.,mode='tau',amp=1.,head=0.,axis='total'):
    e,up,v,dt=args
    w=1.-1./(1.+(v/speed)**4)
    if mode=='tau': tau=short+(long-short)*w
    elif mode=='rate':tau=1/((1-w)/short+w/long)
    elif mode=='instant':tau=long
    alpha=np.exp(-dt/tau)
    rv=np.zeros_like(e)
    for k in range(1,len(e)):rv[k]=alpha[k]*(rv[k-1]+e[k])
    yaw=np.sum(rv*up,axis=1)[:,None]*up
    h=rv-yaw
    if mode=='instant':h*=w[:,None]
    return amp*h+head*yaw
def analyze(n):
    a=inputs(n); x=a['raw'];args=factors(a,x)
    result=[]
    tests=dict(start=dict(amp=0.),fixed1=dict(long=1.),fixed15=dict(short=15.),slow=dict(mode='instant'),tau={},rate=dict(mode='rate'),limited=dict(short=.5),no_short=dict(short=.05),high=dict(short=1.,long=25.),fast=dict(short=1.,long=10.))
    for k,params in tests.items():
        rv=rotvar(args,**params);p=apply(x,rv)
        q=evaluate_run(a,p);r=decompose(a,publish(a,p)[0])
        result.append(dict(ds=n,variant=k,**q,vertical=r[1],horizontal=r[2]))
    print(n,*[f"{v['ape']:.4f}" for v in result],flush=True)
    return result
if __name__=='__main__':
    rows=[r for n in DS for r in analyze(n)]
    with (root/'dynamic.csv').open('w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
