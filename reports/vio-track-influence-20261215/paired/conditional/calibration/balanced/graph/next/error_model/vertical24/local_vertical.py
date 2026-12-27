"""Accelerometer gravity tilt as a band-limited observation.
Use a causal weighted local regression to estimate the local trend and tilt deviation.
No ground truth used to construct outputs.
"""
from gravity import *
def avg(x):
    return np.cumsum(x,axis=0)
def trend(t,g,ok,span=20.,order=1):
    # time relative to most recent sample; return constant and linear predictions
    l=t.searchsorted(t-span)
    def sums(x):
        c=np.cumsum(x,axis=0)
        return c-np.concatenate([np.zeros_like(c[:1]),c],axis=0)[l]
    u=t-t[0];w=ok.astype(float)
    n=np.maximum(1.,sums(w));m=sums(w*u)/n
    var=np.maximum(.01,sums(w*u*u)/n-m*m)
    h=w[:,None]*g
    level=sums(h)/n[:,None]
    slope=(sums(h*u[:,None])/n[:,None]-level*m[:,None])/var[:,None]
    # Regularize slope during warmup or after dropped sensor data.
    den=var+.25
    pred=level+slope*((u-m)*var/den*order)[:,None]
    return unit(pred)
def local(z,span=3.,smooth=.8,frame='visual',reference=15.,order=1.,cap=.05,speed=3.,tau=15.,strength=1.,vel=1.,floor=0.,speed_ref=3.,mode='blend'):
    t=z['t']
    g,ok,v,m=window(z,span,smooth,frame,'avg',vel)
    ref=trend(t,g,ok,reference,order)
    d=np.cross(g,ref)
    high=(v/speed)**4/(1.+(v/speed)**4)
    if mode=='blend':
        d0=solve(z,span=5.,smooth=.5,frame='visual',integral='ends',tau=tau,speed=speed_ref)
    else:d0=np.zeros_like(d)
    w=ok*(floor+(1.-floor)*high)
    return d0+d*(w*strength*np.minimum(1.,cap/np.maximum(norm(d),1.e-9)))[:,None]
def suite():
    rows=[]
    for variant in ['main','wide']:
        for n in routes:
            a=load(n,variant);z=prep(a)
            rows.append(evaluate(a,a['y'],'current'))
            for span in (1.,2.,4.,6.,10.):
                for frame in ('visual','gyro'):
                    for ref in (5.,10.,20.,40.,80.):
                        for order in [0.,1.]:
                            for gain in [.5,1.]:
                                name=f'{frame}-{span:g}-{ref:g}-{order:g}-{gain:g}'
                                d=local(z,span=span,reference=ref,frame=frame,order=order,strength=gain)
                                rows.append(evaluate(a,rotate(z['y'],d),name))
            print(n,variant,flush=True)
            write('local.csv',rows)
if __name__=='__main__':suite()
