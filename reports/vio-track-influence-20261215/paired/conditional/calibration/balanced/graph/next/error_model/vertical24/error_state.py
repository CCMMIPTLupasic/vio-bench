"""Small-angle observer for a visual orientation error and two sensor biases.
The C++ kernel and independent NumPy implementation use the same equations.
"""
from finalist import *
from vertical_bias import average_R
from scipy.stats import qmc
import ctypes
@dataclass(frozen=True)
class Noise:
    span:float=3.
    smooth:float=.8
    sigma:float=.01
    walk:float=.003
    gyro0:float=.001
    gyrow:float=.0001
    acc0:float=.1
    accw:float=.002
    tau:float=60.
    bound:float=.05
    ref:float=10.
    robust:float=3.
    obs_weight:float=1.
def samples(a,z,c):
    key=('es',c.span,c.smooth,c.ref)
    if key in z['cache']:return z['cache'][key]
    t=z['t'];H=z['H'];dt=np.r_[0.,np.diff(t)]
    u,g,ok,v=base_obs(z,c.span,c.smooth)
    ref=unit(np.cumsum(g*(ok*np.exp(-(t-t[0])/c.ref))[:,None],axis=0))
    M=mm(tr(H),average_R(z,'gyro',c.span,c.smooth))
    P=np.eye(3)-ref[:,:,None]*ref[:,None,:]
    I=R.from_matrix(H)
    dw=np.vstack([np.zeros(3),(I[:-1].inv()*I[1:]).as_rotvec()])
    q=R.from_quat(a['post'][:,4:])
    frame=(q[:-1]*R.from_rotvec(.5*(q[:-1].inv()*q[1:]).as_rotvec())).as_matrix()
    frame=np.concatenate([q[:1].as_matrix(),frame])
    # z = tilt + delay * R b_g - [up] R b_a / g .
    A=np.concatenate([P,.5*(c.span+c.smooth)*mm(P,M),-mm(skew(ref),M)/9.81],axis=2)
    B=-mm(P,frame)*dt[:,None,None]
    live=(a['gyro'][:,4]>0)&(np.r_[0.,a['gyro'][:-1,4]]>0)&(dt<=1.)
    arr=np.c_[dt,ok,live,vecmul(P,dw),np.cross(g,ref),A.reshape(-1,27),B.reshape(-1,9)]
    z['cache'][key]=np.ascontiguousarray(arr),ref,v
    return z['cache'][key]
def state_ref(arr,c):
    x=np.zeros(9);P=np.diag(np.repeat([.01**2,c.gyro0**2,c.acc0**2],3))
    out=[]
    for r in arr:
        dt=r[0];A=r[9:36].reshape(3,9)
        if not r[2]:x[:3]=0.
        else:
            F=np.eye(9);F[:3,:3]*=np.exp(-dt/c.tau)
            F[:3,3:6]=r[36:].reshape(3,3)
            x=vecmul(F,x);x[:3]+=r[3:6]
            Q=np.diag(np.repeat([c.walk**2,c.gyrow**2,c.accw**2],3)*dt)
            P=mm(mm(F,P),F.T)+Q
        if r[1]:
            e=r[6:9]-vecmul(A,x)
            V=c.sigma**2*max(1.,c.span/dt)
            if c.robust>0:V*=max(1.,np.linalg.norm(e)/(c.robust*c.sigma))
            C=mm(P,A.T);W=mm(A,C)+V*np.eye(3)
            gain=np.linalg.solve(W,C.T).T
            x+=vecmul(gain,e)
            P-=mm(gain,C.T)
        out.append(x.copy())
    return np.array(out)
@lru_cache(None)
def kernel_es():
    func=ctypes.CDLL(str(root/'error_state.dylib')).observer
    array=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
    func.argtypes=[ctypes.c_int,array,array,array]
    func.restype=ctypes.c_int
    return func
def predict_es(a,z,c,verify=False):
    arr,ref,v=samples(a,z,c)
    config=np.array([c.gyro0,c.acc0,c.tau,c.walk,c.gyrow,c.accw,c.sigma,c.span,c.robust])
    out=np.zeros((len(arr),9))
    if kernel_es()(len(arr),arr,config,out):raise FloatingPointError
    if verify:np.testing.assert_allclose(state_ref(arr,c),out,atol=2.e-10,rtol=0.)
    d=out[:,:3].copy();d-=dot(d,ref)[:,None]*ref
    w=arr[:,1]/(1.+(v/3.)**4)
    if 'fast' not in z['cache']:
        k=parameters('half');z['cache']['fast']=replace(k,limit=0.).delta(z)
    high=z['cache']['fast']
    return sat(d,c.bound)*(w*c.obs_weight)[:,None]+high,out
def candidates_es():
    yield 'nominal',Noise()
    for label,vs in [('bound',[.035,.07,.10]),('tau',[5.,15.,120.,300.]),('gyro0',[.0001,.004,.010]),('acc0',[.001,.03,.25]),('walk',[.001,.01,.03]),('sigma',[.003,.03,.1]),('span',[1.,2.,5.,8.]),('ref',[5.,15.,40.])]:
        for v in vs:yield f'{label}-{v}',replace(Noise(),**{label:v})
    ranges=dict(sigma=(.002,.04),walk=(.0005,.02),gyro0=(.0001,.007),gyrow=(1.e-6,.0005),acc0=(.002,.3),accw=(.0001,.03),tau=(4.,200.),bound=(.035,.1))
    for j,u in enumerate(qmc.Sobol(len(ranges)+3,seed=919).random_base2(8)):
        opts={k:lo*(hi/lo)**t for (k,(lo,hi)),t in zip(ranges.items(),u)}
        opts.update(span=[1.5,3.,5.,8.][int(4*u[-3])],smooth=[.5,1.5][int(2*u[-2])],ref=[5.,15.][int(2*u[-1])])
        yield f'fit-{j:03d}',Noise(**opts)
def pilot():
    rows=[];cfgs=list(candidates_es())
    write('settings-es.csv',[dict(model=k,**asdict(c)) for k,c in cfgs])
    for v in ['main','wide','recentB','recentA','wideB']:
        for n in routes:
            a=load(n,v);z=prep(a)
            rows.extend([evaluate(a,a['y'],'current'),evaluate(a,corrected(a,'half'),'locked')])
            for tag,c in cfgs:
                d,out=predict_es(a,z,c,verify=tag=='nominal')
                rows.append(evaluate(a,rotate(a['post'],d),tag))
            write('es.csv',rows)
            print(n,v,flush=True)
if __name__=='__main__':pilot()
