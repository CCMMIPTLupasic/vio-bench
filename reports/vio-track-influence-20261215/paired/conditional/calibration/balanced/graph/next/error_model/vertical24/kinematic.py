"""Resolve packet displacement, endpoint velocity and effective vertical together."""
from local_vertical import *
import ctypes
from functools import lru_cache
@lru_cache(None)
def kernel():
    func=ctypes.CDLL(str(root/'kinematic.dylib')).run_filter
    array=np.ctypeslib.ndpointer(dtype=np.float64,ndim=2,flags='C_CONTIGUOUS')
    func.argtypes=[ctypes.c_int,array,array,ctypes.c_double]
    func.restype=ctypes.c_int
    return func
def integral(a,y):
    # Hold a world-frame measurement until the next sample. Match the native stream.
    t=y[:,0];s=a['stamps'];start=max(0,s.searchsorted(t[0],'right')-1)
    stop=s.searchsorted(t[-1],'right')
    x=s[start:stop]
    idx=np.clip(t.searchsorted(x,side='right')-1,0,len(t)-2)
    q=R.from_quat(y[:,4:]);inc=(q[:-1].inv()*q[1:]).as_rotvec()
    w=np.maximum(0,(x-t[idx])/(t[idx+1]-t[idx]))
    f=(q[idx]*R.from_rotvec(inc[idx]*w[:,None])).apply(a['acc'][start:stop])
    d=np.diff(x)[:,None]
    F=cum(d*f[:-1]);J=cum((F[1:]+F[:-1])*.5*d)
    b=np.maximum(0,x.searchsorted(t,'right')-1);dt=np.maximum(0,t-x[b])[:,None]
    return F[b]+f[b]*dt,J[b]+dt*(F[b]+.5*f[b]*dt)
def data(a,y=None):
    if y is None:y=a['post']
    t=y[::2,0]
    F,J=integral(a,y)
    dt=np.diff(t);v=np.diff(y[::2,1:4],axis=0)/dt[:,None]
    r=np.zeros((len(dt),17))
    r[:,0]=dt;r[:,1:4]=v;r[:,4:7]=np.diff(F[::2],axis=0)
    r[:,7:10]=np.diff(J[::2],axis=0)/dt[:,None]-F[::2][:-1]
    r[:,14]=(t[:-1]>=a['stamps'][0])&(dt<1.)&(t[1:]-a['stamps'][np.maximum(0,a['stamps'].searchsorted(t[1:],'right')-1)]<=.05)
    c=a['cov'][:,9,9]
    sig=np.sqrt(c)/np.maximum(.3,a['log'][:,1])
    r[:,15]=np.where(np.isfinite(sig),sig,.06)
    r[:,16]=a['log'][:,2]
    return r
def fit(r,sigma=.025,sv=.04,sg=.04,sa=.1,robust=4.,unc=0.,miss=1.,pos=0.,rel=0.):
    r=r.copy()
    # unc = elasticity of the prior SD wrt estimated packet uncertainty.
    r[:,10]=sigma*np.clip(r[:,15]/.012,.25,4.)**unc*np.where(r[:,16]<10,miss,1.)
    r[:,11]=np.sqrt(sv**2+(pos/r[:,0])**2+(norm(r[:,1:4])*rel)**2)
    r[:,12]=sg;r[:,13]=sa
    out=np.zeros((len(r),12))
    fail=kernel()(len(r),r,out,robust)
    if fail or not np.isfinite(out).all():raise ValueError(f'filter failed {fail}')
    return out
def scales(r,res,amount=1.,mode='gain',cap=.1,speed=0.,center=0.):
    v=norm(r[:,1:4])
    if mode=='gain':s=res[:,0]
    elif mode=='v':
        s=dot(res[:,1:4]-r[:,1:4],r[:,1:4])/np.maximum(v*v,1.e-5)
    else:raise ValueError(mode)
    w=1./(1.+(speed/np.maximum(v,.001))**4)
    s=np.clip(s,-cap,cap)*w*r[:,14]
    if center:
        u=v*r[:,0];s=s-np.r_[0.,np.cumsum(s*u)[:-1]]/(center+np.r_[0.,np.cumsum(u)[:-1]])
    return np.repeat(1.+s*amount,2)
def scaled(y,sc):
    y=y.copy()
    y[1:,1:4]=y[0,1:4]+np.cumsum(np.diff(y[:,1:4],axis=0)*sc[:,None],axis=0)
    return y
def variants():
    for sv in [.02,.08]:
        for sg in [.01,.06,.2]:
            for sa in [.03,.12,.4]:
                for sigma in [.01,.03,.06]:
                    for unc in [0.,1.]:
                        opts=dict(sv=sv,sg=sg,sa=sa,sigma=sigma,unc=unc)
                        yield '-'.join(f'{v:g}' for v in opts.values()),opts
def main():
    out=[]
    for v in ('main','wide'):
        for n in routes:
            a=load(n,v);r=data(a)
            F,_=integral(a,a['post'])
            np.testing.assert_allclose(a['tilt'][:,:3],F,atol=1.e-7,rtol=0.)
            out.append(evaluate(a,a['y'],'current'))
            for tag,opts in variants():
                solution=fit(r,**opts)
                for center in (0.,5.):
                    sc=scales(r,solution,center=center)
                    out.append(evaluate(a,scaled(a['y'],sc),tag+f'-{center:g}'))
            print(n,v,flush=True);write('kinematic.csv',out)
if __name__=='__main__':main()
