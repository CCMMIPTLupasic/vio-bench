"""Estimate local vertical with velocity-compensated impulse in either gyro or visual frame."""
from common import *
def cum(x):
    return np.vstack([np.zeros((1,x.shape[1])),np.cumsum(x,axis=0)])
def prep(a):
    y=a['post'];t=y[:,0];D=R.from_quat(a['gyro'][:,:4])*R.from_quat(y[:,4:]).inv()
    H=D.as_matrix()
    # Frame drift is small on the single camera interval.
    dg=R.from_rotvec(.5*(D[:-1].inv()*D[1:]).as_rotvec())
    impulse=a['tilt'][:,:3]
    Ia=cum((D[:-1]*dg).apply(np.diff(impulse,axis=0)))
    # Exact time integral of the piecewise-linear velocity impulse, matching avg visual velocity.
    L=np.r_[0.,np.cumsum(norm(np.diff(y[:,1:4],axis=0)))]
    cached={}
    return dict(y=y,t=t,H=H,I=impulse,Ia=Ia,L=L,first=a['stamps'][0],cache=cached)
def window(z,span,smooth,frame='gyro',integral='avg',vel=1.):
    y,t,H,I,L=[z[k] for k in ('y','t','H','I','L')]
    key=(smooth,frame,integral,vel)
    if key in z['cache']:u,b=z['cache'][key]
    else:
        b=np.minimum(t.searchsorted(t-smooth),np.maximum(0,np.arange(len(y))-1))
        dt=np.maximum(.001,t-t[b])
        if frame=='gyro':
            F=z['Ia']
            x=cum(vecmul(.5*(H[1:]+H[:-1]),np.diff(y[:,1:4],axis=0)))
        else:
            F=I;x=y[:,1:4]
        v=(x-x[b])/dt[:,None]
        # Average impulse over the same interval as velocity, not just its endpoints.
        if integral=='avg':
            J=cum(.5*(F[1:]+F[:-1])*np.diff(t)[:,None])
            avg=(J-J[b])/dt[:,None]
        else:avg=.5*(F+F[b])
        u=avg-vel*v
        z['cache'][key]=(u,b)
    i=t.searchsorted(t-span)
    dt=t-t[i]; et=.5*((t-t[i])+(t[b]-t[b[i]]))
    d=u-u[i]
    if frame=='gyro':d=vecmul(H.transpose(0,2,1),d)
    g=unit(d);mag=norm(d)/np.maximum(.001,et)
    speed=(L-L[i])/np.maximum(.001,dt)
    ok=(dt>=span-.3)&(b[i]>0)&(t[b[i]]>=z['first'])&(mag>6)&(mag<14)
    return g,ok,speed,mag
def solve(z,span=5.,smooth=.5,frame='gyro',integral='avg',vel=1.,speed=3.,power=4.,tau=15.,cap=.05,amp=1.,ref=None):
    g,ok,v,m=window(z,span,smooth,frame,integral,vel)
    w=ok/(1+(v/speed)**power)
    t=z['t']
    if ref is None:ref=unit(np.cumsum(g*(ok*np.exp(-(t-t[0])/tau))[:,None],axis=0))
    tilt=np.cross(g,ref)
    return tilt*(amp*w*np.minimum(1.,cap/np.maximum(norm(tilt),1.e-9)))[:,None]
def suite():
    cases={'reference':dict(frame='visual',integral='ends'),'visual_avg':dict(frame='visual'),'gyro_ends':dict(integral='ends'),'gyro':{}}
    for frame in ('visual','gyro'):
        for speed in [3.,6.,1.e5]:
            for span in [2.,5.,10.]:
                for smooth in [.5,1.]:
                    opts=dict(frame=frame,speed=speed,span=span,smooth=smooth)
                    cases[f'{frame}_{speed}_{span}_{smooth}']=opts
    rows=[]
    for n in routes:
        a=load(n);z=prep(a)
        for tag,cfg in cases.items():
            d=solve(z,**cfg)
            y=rotate(z['y'],d)
            if tag=='reference':
                print(n,'delta max',np.max(abs(d-a['tilt'][:,3:6])),flush=True)
            rows.append(evaluate(a,y,tag))
    write('vertical-pilot.csv',rows)
if __name__=='__main__':suite()
