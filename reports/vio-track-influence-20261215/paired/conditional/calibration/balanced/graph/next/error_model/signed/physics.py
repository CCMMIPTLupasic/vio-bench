"""Forward tests of effects that can be confused with a Y-axis scale mismatch."""
from models import *
from validate_shapes import metrics
from tools.native_joint.motion_bias import integrate

def signals(a,data):
    t0=a['native'][0,0]
    start,end=data[:,:2].T+t0
    dt=end-start
    ts=a['stamps']
    C=a['T'][:3,:3]
    acc=np.einsum('ij,jk->ik',a['acc'],C)
    rates=np.einsum('ij,jk->ik',a['rates'],C)
    knots=np.unique(np.r_[start,end])
    assert knots[0]>=ts[0]-1.e-6 and knots[-1]<=ts[-1]+1.e-6
    R=integrate(knots,a['stamps'],a['rates'])
    w=np.einsum('ij,jk->ik',(R[np.searchsorted(knots,start)].inv()*R[np.searchsorted(knots,end)]).as_rotvec(),C)/dt[:,None]
    np.testing.assert_allclose(w[:,1],data[:,2],atol=2.e-6,rtol=0.)
    def mean(z):
        out=[]
        for l,r in zip(start,end):
            i,j=ts.searchsorted([l,r],side='right')
            weights=np.diff(np.r_[l,ts[i:j],r])/(r-l)
            out.append(np.einsum('i,ij->j',weights,z[i-1:j]))
        return np.array(out)
    # First-order effect of advancing both gyro interval endpoints.
    i=ts.searchsorted(start,side='right')-1
    j=ts.searchsorted(end,side='right')-1
    deriv=(rates[j,1]-rates[i,1])/dt
    force=mean(acc)
    speed=w[:,1]
    return np.column_stack((np.ones(len(w)),speed,w[:,0],w[:,2],force,deriv,speed**3))
def fit(X,y,sd):
    z=np.zeros(X.shape[1]);z[0]=np.median(y)
    for _ in range(6):
        r=y-np.einsum('ij,j->i',X,z)
        s=max(.001,1.4826*np.median(np.abs(r)))
        w=1/np.sqrt(1+(r/(1.5*s))**2)
        H=np.einsum('ni,n,nj->ij',X,w,X)+np.diag((s/np.asarray(sd))**2)
        z=np.linalg.solve(H,np.einsum('ni,n,n->i',X,w,y))
    return z

def run():
    terms={'linear':[], 'cross':[2,3], 'force':[4,5,6], 'lag':[7], 'cubic':[8]}
    sigmas=np.array([np.inf,.03,.01,.01,.001,.001,.001,.010,.03])
    rows=[];coefs=[]
    for n in routes:
        a=load(n,'main')
        duration=np.ptp(a['native'][:,0])
        for method,data in [('graph',graph(a)),('pnp',pnp(a,n))]:
            X=signals(a,data)
            for name,ix in terms.items():
                cols=[0,1]+ix
                all_errors=[]
                for i in [2,3,4]:
                    split=i*duration/5
                    fit_mask=data[:,1]<=split
                    test=(data[:,0]>=split)&(data[:,1]<=(i+1)*duration/5+1.e-6)
                    z=fit(X[fit_mask][:,cols],data[fit_mask,3],sigmas[cols])
                    err=data[test,3]-np.einsum('ij,j->i',X[test][:,cols],z)
                    all_errors.append(err)
                    coeff=np.zeros(X.shape[1]);coeff[cols]=z
                    coefs.append(dict(ds=n,source=method,model=name,cut=split,**dict(zip(['bias','k','wx','wz','fx','fy','fz','lag','cubic'],coeff)),**metrics(err)))
                row=dict(ds=n,source=method,model=name,**metrics(np.concatenate(all_errors)))
                rows.append(row)
                if name=='linear':
                    base=next(r for r in read('angles.csv') if r['ds']==n and r['source']==method and r['model']==name and r['group']=='all')
                    np.testing.assert_allclose(row['mae'],float(base['mae']),atol=1.e-6)
            print(n,method,*[round(r['mae'],5) for r in rows[-len(terms):]],flush=True)
    write('physics.csv',rows)
    write('physics-fits.csv',coefs)
if __name__=='__main__':run()
