"""Estimate local similarity of acceleration fluctuations. Freeze inputs before checking APE."""
from contrast import *
def prepare_inputs(a,y):
    o=clipped(observations(a,y));cfg=Options(unc=2.)
    t=o['t'];dt=np.diff(t);vel=o['v'];dv=np.diff(vel,axis=0)
    H,A,b=factors(a,o,cfg)
    # Derivative of the normal-equation RHS wrt a change in assumed acceleration.
    J=np.zeros((len(dt),23,3))
    J[:,:3]=J[:,7:10]=.5*tr(skew(o['u']))
    J[:,4:7]=-np.eye(3);J[:,11:14]=np.eye(3)
    J[:,14:17]=dt[:,None,None]*np.eye(3);J[:,17:20]=dt[:,None,None]*tr(o['M'])
    J/=cfg.accel**2
    acc=o['u']/dt[:,None];vis=dv/dt[:,None]
    start=0;ends=t.searchsorted(t-cfg.span)
    items=[]
    for j in range(len(t)):
        if not o['valid'][j]:start=j+1;continue
        i=max(start,ends[j])
        if j-i<2:continue
        sl=slice(i,j)
        w=dt[sl]/np.sum(dt[sl])
        def centre(x):return x[sl]-w@x[sl]
        F=centre(acc);V=centre(vis)
        speed=np.mean(norm(vel[i:j+1]))
        direction=unit(vel[i:j+1].mean(0))
        proj=F@direction;projv=V@direction
        f2=w@dot(F,F);v2=w@dot(V,V);fv=w@dot(F,V)
        long2=w@(proj**2);longv=w@(projv**2);longcross=w@(proj*projv)
        def rho(a,b,c):return float(np.clip(c/np.sqrt(a*b+1.e-10),0.,1.))
        def gain(a,b,c):return float(np.clip(c/(a+1.e-8),0.,1.))
        scales=dict(none=0.,full=1.,rho=rho(f2,v2,fv),longrho=rho(long2,longv,longcross),ratio=gain(f2,v2,fv),longratio=gain(long2,longv,longcross))
        for m in [.25,.5,1.]:
            scales['energy_'+str(m)]=f2/(f2+m**2)
            scales['axis_'+str(m)]=long2/(long2+m**2)
        for m in [.5,1.,2.,3.]:
            scales['motion_'+str(m)]=speed**2/(speed**2+m**2)
        # One local linear system for all these scalar weight changes.
        d=vecmul(J[sl],F)
        p0,_=solve_window(H[i:j+1],A[sl],b[sl],cfg,history=True)
        p1,_=solve_window(H[i:j+1],A[sl],b[sl]-d,cfg,history=True)
        count=min(len(p0),5)
        items.append((j,p0[::-1][:count],p1[::-1][:count],scales))
    return items
def sweep(n):
    a=source(root.parent,n)
    rows=[]
    for key,y in candidates(a):
        if key not in ('locked','middle-mild'):continue
        items=prepare_inputs(a,y)
        for model in items[-1][-1]:
            h=np.zeros((len(y)//2,5,7));w=[]
            for j,right,left,scales in items:
                k=scales[model]
                h[j,:len(right)]=k*right+(1.-k)*left
                w.append(k)
            row=evaluate(a,aggregate(y,h,4),model)
            rows.append(dict(base=key,weight=np.mean(w),**row))
        if key=='middle-mild':break
    print(n,[(r['model'],round(float(r['ape']),4)) for r in rows if r['base']=='middle-mild'],flush=True)
    write('shrink-'+n+'.csv',rows)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in sys.argv[1:]:sweep(n)
