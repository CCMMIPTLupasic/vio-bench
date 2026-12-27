"""Linearized causal joint optimization at packet centres.

Local x_j = (left attitude increment, fractional distance correction, change
in mean world velocity). Shared nuisance vector b = (effective upward gravity,
accelerometer bias, gyro bias) inside each sliding window.
Only the latest packet is applied, all other packet corrections are discarded.
"""
from combine import *
from scipy.linalg import cholesky_banded,cho_solve_banded
from dataclasses import replace
def skew(x):
    a,b,c=x.T;z=np.zeros_like(a)
    return np.stack([z,-c,b,c,z,-a,-b,a,z],axis=1).reshape(-1,3,3)
def tr(a):return a.swapaxes(-1,-2)
def mm(a,b):return np.einsum('...ik,...kj->...ij',a,b)
@dataclass(frozen=True)
class Options:
    span:float=3.
    angle:float=.003
    tilt:float=.002
    vel:float=.02
    velrel:float=.002
    sig:float=.03
    unc:float=1.
    gyro:float=.0015
    accel:float=.12
    ba:float=.15
    bg:float=.003
    prior:str='full'
    clip:float=.1
    dof:str='all'
    @property
    def border(self):
        return np.diag(np.repeat([1.e-6,self.ba**-2,self.bg**-2],3))
def observations(a,y):
    # Centre times correspond to average velocity over each two-frame packet.
    r=data(a,y)
    dt=r[:,0];t=y[::2,0];centre=t[:-1]+dt*.5
    v=r[:,1:4];u=r[:-1,4:7]+np.diff(r[:,7:10],axis=0)
    q=R.from_quat(y[1::2,4:]);w=R.from_quat(a['gyro'][1::2,:4])
    dq=(q[:-1]*w[:-1].inv()*w[1:]*q[1:].inv()).as_rotvec()
    M=(q[:-1]*R.from_rotvec(.5*(q[:-1].inv()*q[1:]).as_rotvec())).as_matrix()
    valid=r[:,14].astype(bool)&(a['gyro'][1::2,4]>0)
    return dict(t=centre,v=v,u=u,dq=dq,M=M,r=r,valid=valid)
def covariance(a,o,c):
    v=o['v'];r=o['r'];C=a['cov'];ok=np.isfinite(C[:,9,9])
    # Approximate average rotation for two steps of equal weight using endpoint corrections.
    P=np.zeros((4,10));P[:3,:3]=np.eye(3)*.5;P[:3,3:6]=np.eye(3)*.25;P[3,9]=1.
    S=mm(mm(P,np.nan_to_num(C)),P.T)
    S[~ok,:3,:3]=np.eye(3)*1.e-6;S[~ok,3,3]=.06**2
    rho=np.sqrt(np.maximum(1.e-15,S[:,3,3]))
    sd=c.sig*np.clip(r[:,15]/.012,.25,4.)**c.unc
    S[:,3,:]*=(sd/rho)[:,None];S[:,:,3]*=(sd/rho)[:,None]
    S[:,:3,:]*=c.tilt/.001;S[:,:,:3]*=c.tilt/.001
    if c.prior in ['isotropic','fixed']:
        S[:,:3,:]=0.;S[:,:,:3]=0.;S[:,:3,:3]=np.eye(3)*c.tilt**2
    elif c.prior=='diag':
        S[:,:3,3]=0.;S[:,3,:3]=0.
    if c.prior=='fixed':S[:,3,3]=c.sig**2
    S[:,:3,:3]+=c.angle**2*np.eye(3)
    return S
def factors(a,o,c):
    v,u,M,q,t=[o[k] for k in ('v','u','M','dq','t')]
    n=len(t);dt=np.diff(t);eye=np.eye(3)
    H=np.zeros((n,7,7));H[:,:4,:4]=np.linalg.inv(covariance(a,o,c))
    # v+dv = v + theta x v + s v + visual noise
    L=np.zeros((n,3,7));L[:,:,:3]=skew(v);L[:,:,3]=-v;L[:,:,4:]=eye
    H+=mm(tr(L),L)/(c.vel**2+c.velrel**2*dot(v,v))[:,None,None]
    # [x_prev, x_next, g, b_a, b_g] and observation
    J=np.zeros((n-1,6,23))
    J[:,:3,:3]=-eye;J[:,:3,7:10]=eye;J[:,:3,20:]=M*dt[:,None,None]
    J[:,3:,:3]=J[:,3:,7:10]=.5*skew(u)
    J[:,3:,4:7]=-eye;J[:,3:,11:14]=eye
    J[:,3:,14:17]=eye*dt[:,None,None];J[:,3:,17:20]=M*dt[:,None,None]
    b=np.c_[q,u-np.diff(v,axis=0)]
    prec=np.repeat(np.stack([np.full(len(dt),c.gyro**-2),1./(c.accel**2*dt)],axis=1),3,axis=1)
    w=tr(J)*prec[:,None,:]
    return H,mm(w,J),vecmul(w,b)
# Solve one window by eliminating the local band, then the nine shared variables.
def solve_window(H,A,b,c,check=False,*,history=False):
    m=len(H)
    diag=H.copy()
    diag[:-1]+=A[:,:7,:7];diag[1:]+=A[:,7:14,7:14]
    lower=A[:,7:14,:7]
    cross=np.zeros((m,7,9));rhs=np.zeros((m,7))
    cross[:-1]+=A[:,:7,14:];cross[1:]+=A[:,7:14,14:]
    rhs[:-1]+=b[:,:7];rhs[1:]+=b[:,7:14]
    C=A[:,14:,14:].sum(0)+c.border;z=b[:,14:].sum(0)
    U=cross.reshape(-1,9);y=rhs.ravel()
    if check:
        Q=np.zeros((7*m+9,7*m+9));Q[-9:,-9:]=C;Q[:-9,-9:]=U;Q[-9:,:-9]=U.T
        for i in range(m):
            lo=slice(7*i,7*i+7)
            Q[lo,lo]=diag[i]
            if i:
                hi=slice(7*i-7,7*i)
                Q[lo,hi]=lower[i-1];Q[hi,lo]=lower[i-1].T
        dense=np.linalg.solve(Q,np.r_[y,z])
    D=np.zeros((14,7*m))
    # Banded storage, one diagonal and one lower block per node.
    D[di[0][:,None],(di[1][:,None]+7*np.arange(m))]=diag[:,di[2],di[1]].T
    D[li[0][:,None],(li[1][:,None]+7*np.arange(m-1))]=lower[:,li[2],li[1]].T
    F=cholesky_banded(D,lower=True,check_finite=False)
    W=cho_solve_banded((F,True),np.column_stack([U,y]),check_finite=False)
    schur=C-mm(U.T,W[:,:9])
    bias=np.linalg.solve(schur,z-vecmul(U.T,W[:,9]))
    x=W[-7:,9]-vecmul(W[-7:,:9],bias)
    if check:np.testing.assert_allclose(np.r_[x,bias],dense[-16:],atol=2.e-8,rtol=1.e-6)
    if history:
        path=(W[:,9]-vecmul(W[:,:9],bias)).reshape(-1,7)
        if check:np.testing.assert_allclose(path.ravel(),dense[:-9],atol=2.e-8,rtol=1.e-6)
        return path,bias
    return np.r_[x,bias]
i,j=np.tril_indices(7);di=(i-j,j,i)
i,j=np.indices((7,7)).reshape(2,-1);li=(7+i-j,j,i)
def solve_all(a,o,c,check=False):
    t=o['t'];H,A,b=factors(a,o,c)
    valid=o['valid'];ends=t.searchsorted(t-c.span)
    out=np.zeros((len(t),16));start=0
    for j in range(len(t)):
        if not valid[j]:start=j+1;continue
        i=max(start,ends[j])
        if j-i<2:continue
        out[j]=solve_window(H[i:j+1],A[i:j],b[i:j],c,check=check and (j%100==15))
    assert np.isfinite(out).all()
    return out
def apply(y,out,turn=1.,scale=1.,clip=.10):
    D=out[:,:3]
    D=D*np.minimum(1.,.02/np.maximum(norm(D),1.e-8))[:,None]*turn
    s=1.+np.repeat(np.clip(out[:,3],-clip,clip),2)*scale
    return rotate(y,np.vstack([np.zeros(3),np.repeat(D,2,axis=0)]),s)
def pilot():
    rows=[]
    for v in ['main','wide']:
        for n in routes:
            a=load(n,v)
            y=combined(a,metric=None)
            o=observations(a,y)
            rows.extend([evaluate(a,a['y'],'current'),evaluate(a,y,'tilt'),evaluate(a,combined(a,axis='corrected'),'filter')])
            for i,c in enumerate([Options(),Options(span=1.),Options(span=6.),Options(prior='fixed'),Options(prior='isotropic'),Options(accel=.04),Options(angle=.01)]):
                out=solve_all(a,o,c,check=i==0)
                for tag,trn,s in [('full',1.,1.),('rot',1.,0.),('scale',0.,1.)]:
                    rows.append(evaluate(a,apply(y,out,trn,s),f'{i}-{tag}'))
            print(n,v,flush=True)
            write('joint.csv',rows)
if __name__=='__main__':pilot()
