"""Noncausal diagnostic. Scale blocks to match the reference chord."""
from diagnose import *
def analyze(variant):
 a=load('m3ed',variant)
 p=np.load('../m3ed-'+variant+'-checked.npz')['p']
 j,i,q,v,e,up=project(a,p)
 tt=p[:,0];gt=a['gt']
 t=.5*(tt[1:]+tt[:-1])
 g=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t)
 b=midpoint(R.from_quat(p[:,4:]))
 step=b.inv().apply(np.diff(p[:,1:4],axis=0))
 base=midpoint(q)
 err=g*base.inv();axis=np.broadcast_to(up,(len(b),3));quat=err.as_quat()
 twist=R.from_quat(np.c_[dot(quat[:,:3],axis)[:,None]*axis,quat[:,3]])
 tilt=twist.inv()*err
 for label,r in [('TWIG',base),('tilt',tilt*base),('full',g)]:
    dx=r.apply(step)
    # Restrict to the shared time range for reference interpolation.
    ref=np.array([np.interp(tt,gt[:,0],x) for x in gt[:,1:4].T]).T
    for block in (0,4,8,16):
        z=dx.copy()
        if block:
            for start in range(0,len(z)-block,block):
                end=start+block
                if tt[end]>gt[-1,0]:break
                z[start:end]*=np.linalg.norm(ref[end]-ref[start])/np.linalg.norm(z[start:end].sum(axis=0))
        path=np.vstack([np.zeros(3),np.cumsum(z,axis=0)])[j]
        yield dict(variant=variant,orientation=label,block=block,ape=rms(align(path,v)-v))
save('lengths.csv',[r for mode in ('main','wide') for r in analyze(mode)])
