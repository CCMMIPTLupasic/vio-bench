"""Estimate a stable accelerometer offset from turns.

Take differences of local specific-force residuals. A constant world vertical
cancels. A constant body bias contributes through the change of mean attitude.
All operations use completed intervals only.
"""
from joint_window import *
def average_R(z,frame,span,smooth):
    t=z['t'];q=R.from_quat(z['y'][:,4:]).as_matrix()
    if frame=='gyro':q=mm(z['H'],q)
    b=np.minimum(t.searchsorted(t-smooth),np.maximum(0,np.arange(len(t))-1))
    i=t.searchsorted(t-span)
    dt=np.diff(t)[:,None]
    F=cum(.5*(q[1:]+q[:-1]).reshape(-1,9)*dt)
    J=cum(.5*(F[1:]+F[:-1])*dt)
    mean=(J-J[b])/np.maximum(.001,t-t[b])[:,None]
    T=.5*(t-t[i]+t[b]-t[b[i]])
    return ((mean-mean[i])/np.maximum(.001,T)[:,None]).reshape(-1,3,3)
def hints(z,span=2.,smooth=.8,frame='gyro'):
    t=z['t'];g,ok,v,m=window(z,span,smooth,frame)
    u=g*m[:,None]
    if frame=='gyro':u=vecmul(z['H'],u)
    A=average_R(z,frame,span,smooth)
    return t,u,A,ok
def estimate(z,span=2.,smooth=.8,frame='gyro',lag=3.,ridge=1.,robust=.15,cap=.3,history=120.):
    key=('hint',span,smooth,frame)
    if key not in z['cache']:z['cache'][key]=hints(z,span,smooth,frame)
    t,u,A,ok=z['cache'][key]
    i=t.searchsorted(t-lag)
    d=u-u[i];X=A-A[i]
    # Account for temporal overlap of adjacent estimates.
    w=(ok&ok[i])*np.r_[0.,np.diff(t)]/max(span,lag)
    if robust:w=w/np.sqrt(1.+(norm(d)/robust)**2)
    H=mm(tr(X),X)*w[:,None,None]
    b=vecmul(tr(X),d)*w[:,None]
    j=t.searchsorted(t-history)
    def integrate(p):
        c=np.cumsum(p,axis=0)
        return c-np.concatenate([np.zeros_like(p[:1]),c],axis=0)[j]
    N=integrate(H);r=integrate(b)
    B=np.linalg.solve(N+np.eye(3)*ridge,r[:,:,None])[:,:,0]
    B*=np.minimum(1.,cap/np.maximum(norm(B),1.e-9))[:,None]
    return B,N
def orientation(z,B,span=5.,smooth=1.5,tau=5.,speed=3.,cap=.05,local_gain=1.,reference=40.,mode='instant'):
    t=z['t']
    key=('low',span,smooth,tau)
    if key not in z['cache']:
        g,ok,v,m=window(z,span,smooth,'visual')
        A=average_R(z,'visual',span,smooth)
        w=ok*np.exp(-(t-t[0])/tau)
        u=g*m[:,None]
        u0=np.cumsum(u*w[:,None],axis=0)
        M0=np.cumsum(A*w[:,None,None],axis=0)
        z['cache'][key]=(u,A,u0,M0,ok,v,w)
    u,A,u0,M0,ok,v,w=z['cache'][key]
    actual=unit(u-vecmul(A,B))
    if mode=='instant':ref=unit(u0-vecmul(M0,B))
    else:ref=unit(np.cumsum(actual*w[:,None],axis=0))
    tilt=np.cross(actual,ref)
    low=tilt*(ok*np.minimum(1.,cap/np.maximum(norm(tilt),1.e-9))/(1.+(v/speed)**4))[:,None]
    # Preserve the high-frequency component, which uses a separate reference.
    key=('band',reference)
    if key not in z['cache']:z['cache'][key]=local(z,span=2.,reference=reference,strength=1.,mode='local')
    return low+local_gain*z['cache'][key]
def configurations():
    yield 'zero',dict()
    for frame in ('gyro','visual'):
        for lag in (1.,3.,7.,15.):
            for ridge in (.05,.25,1.,4.,16.):
                for span in (1.,2.,5.):
                    yield f'{frame}-{lag:g}-{ridge:g}-{span:g}',dict(frame=frame,lag=lag,ridge=ridge,span=span)
def pilot():
    rows=[];stats=[]
    for v in ['main','wide','recentB','recentA','wideB']:
        for n in routes:
            a=load(n,v);z=prep(a)
            rows.extend([evaluate(a,a['y'],'current'),evaluate(a,combined(a,metric=None),'tilt')])
            for tag,cfg in configurations():
                B,N=estimate(z,**cfg)
                if tag=='zero':B*=0.
                y=rotate(z['y'],orientation(z,B))
                rows.append(evaluate(a,y,tag))
                stats.append(dict(ds=n,variant=v,model=tag,x=B[-1,0],y=B[-1,1],z=B[-1,2],avg=norm(B).mean(),
                    peak=norm(B).max(),**{f'lambda{i}':x for i,x in enumerate(np.linalg.eigvalsh(N[-1]))}))
            write('offsets.csv',stats);write('bias.csv',rows)
            print(n,v,flush=True)
if __name__=='__main__':pilot()
