"""One common time shift in the existing joint 3 s normal equations.
Only IMU edge targets vary. The visual estimate, including upstream pose priors, stays frozen.
"""
from bench import *
from clock_model import prefix,at,delay
from primary import startup
from adaptive import pair
from scipy.linalg import cho_factor,cho_solve
from signals import data
import io
from contextlib import redirect_stdout
def timing_columns(w,s,wraw,force):
    """Finite difference in seconds. Maintain the old bias update sequence."""
    t=w.b[:,0];tm=t[1::2];a=prefix(s,wraw);rot=R.from_quat(w.b[:,4:])
    q=at(tm,s,wraw,a)
    orig=q[:-1].inv()*q[1:]
    g=R.from_quat(w.ref['gyro'][1::2,:4])
    b=g[:-1].inv()*g[1:]
    U=rot[1::2]
    h=np.median(np.diff(s))
    def terms(d):
        qr=at(tm+d,s,wraw,a)
        delta=(qr[:-1].inv()*qr[1:])*orig.inv()*b
        y=(U[:-1]*delta*U[1:].inv()).as_rotvec()
        f=ForceIntegral(s-d,force);A=[]
        for i,(ti,u)in enumerate(zip(t,rot)):
            f.advance(ti,u)
            if not i%2:A.append(f.second.copy())
        values=np.diff(A,axis=0)/np.diff(t[::2])[:,None]
        return np.c_[y,np.diff(values,axis=0)]
    J=(terms(h)-terms(-h))/(2*h)
    J[(tm[:-1]<s[0]+h)|(tm[1:]>s[-1]-h)]=0.
    return J,h

class Timed(Window):
    def __init__(self,w,weights,J,prior,sample,mode,imu):
        self.mode=mode;self.imu=imu
        self.J=J.copy()
        self.prior=prior
        self.sample=sample
        if imu=='gyro':self.J[:,3:]=0.
        if imu=='acc':self.J[:,:3]=0.
        self.idx={x:i for i,x in enumerate(w.t[:-1]+.5*np.diff(w.t))}
        self.weights=weights;self.nodes={};self.trace=[]
    def __call__(self,nodes,pairs,means=None):
        A,b=__import__('joint_window').assemble(nodes,pairs,means)
        n=len(nodes);idx=np.array([self.idx[l.time]for l in nodes])
        if self.mode=='neutral':
            mu=0.;sigma=.016/np.sqrt(3.)
        else:
            # No interval contributing PnP to the prior overlaps the current window.
            mu,sigma=self.prior[2*idx[0],:2]
            sigma=np.hypot(sigma,self.sample/np.sqrt(12))
        if self.mode=='fixed':sigma=0.
        g=np.zeros(len(b));H=h=0.
        for i,(left,right) in enumerate(zip(nodes,list(nodes)[1:])):
            if right.time not in self.nodes:
                v=pair(left,right);k=idx[i+1]
                j=self.J[k-1]/np.repeat([.0015,.12*np.sqrt(v.dt)],3)
                weight=np.repeat(self.weights[k,2:],3)
                rhs=np.einsum('ij,i->j',v.J,weight*j)
                self.nodes[right.time]=(rhs,np.sum(weight*j*j),np.sum(weight*j*v.y))
            t,d,r=self.nodes[right.time]
            H+=d;h+=r;g[7*i:7*i+14]+=t[:14];g[-9:]+=t[14:]
        # (J x - y - j tau)^2. The normal system is [A,-g;-g',H] plus the time prior.
        # Solve the 1D Schur complement. Dense reference is checked independently.
        rhs=np.column_stack([b,g])
        u,v=cho_solve(cho_factor(A,check_finite=False),rhs,check_finite=False).T
        variance=sigma*sigma
        supp=H-g@v
        assert supp>=-1.e-6
        den=1.+variance*supp
        d=(mu+variance*(g@u-h))/den
        x=u+v*d
        self.trace.append([nodes[-1].time,mu,sigma,d,sigma/np.sqrt(den),supp])
        if len(self.trace)in (1,11,101) and sigma>0.:
            system=np.block([[A,-g[:,None]],[-g[None,:],np.array([[H+1/variance]])]])
            check=cho_solve(cho_factor(system),np.r_[b,mu/variance-h])
            np.testing.assert_allclose(np.r_[x,d],check,atol=2.e-8)
        return x[:-9].reshape(n,7)

CONFS=[('free','neutral','both'),('fixed','fixed','both'),('lag','lag','both'),('gyrolag','lag','gyro'),('acclag','lag','acc')]
def process(key):
    n,j=key
    name=Path('timed')/f'{n}-{j}.csv'
    if name.exists():return read(name)
    start=perf_counter()
    w=startup(n,j,range(421,429) if j==0 else [421])
    a=data(n);s=a['stamps'];omega=a['rates'];f=a['acc']
    offset=len(a['t'])-len(w.b)
    J,interval=timing_columns(w,s,omega,f)
    if not offset:prior=np.load('clocks/'+n+'.npz')['pnp']
    else:prior=delay(w.b[:,0],s,omega,np.load('optical/'+n+'.npz')['pnp'][offset:,:3])
    with redirect_stdout(io.StringIO()):
        w.evaluate('base'if not j else 'original')
        for tag,mode,imu in CONFS:
            paths={}
            for seed,wt in w.w.items():
                window=Timed(w,wt,J,prior,interval,mode,imu)
                with window.install():
                    paths[seed]=run(dict(w.a,poses=w.b),w.t,next(iter(w.targets.values())),wt)
                if seed==421 and not j:
                    np.savez_compressed('timed/'+n+'-'+tag+'.npz',trace=np.array(window.trace),path=paths[seed])
            w.evaluate(tag,paths=paths)
    for r in w.results:
        if r['model']=='original':r['model']='base'
        ref=w.results[list(w.w).index(r['seed'])]
        assert r['paired']==ref['paired']
        r.update(origin=j/32,pct=100*(r['ape']/ref['ape']-1))
    save(name.with_suffix('.tmp'),w.results);name.with_suffix('.tmp').replace(name)
    print(n,j,round(perf_counter()-start,1),[round(float(r['pct']),2)for r in w.results if r['seed']==421],flush=True)
    return w.results
if __name__=='__main__':
    Path('timed').mkdir(exist_ok=True)
    order=[0,8,16,24]+[i for i in range(1,25) if i%8]
    save('timed.csv',sum(map(process,[(n,j)for j in order for n in ALL]),[]))
