"""Diagnostic without GT. Predict held-out tracks from a strictly older depth correction."""
import sys, csv, io, zipfile
import numpy as np
from rgbd_eval import data
from scipy.spatial.transform import Rotation

def rays(A,K):
    return np.c_[(A-K[:2,2])/np.diag(K)[:2],np.ones(len(A))]
def predict(X,Y,z,h,F,R,train):
    # Fit one 6 DoF motion on half the points by robust bidirectional reprojection.
    # Split by point, so both directions of the same track stay in the same fold.
    x=X[train]*z[train,None];y=Y[train]*h[train,None]
    forward=x@R.T
    t=np.median(y-forward,axis=0)
    # Backward constraint in the destination frame. D=R x+t, Q=R^T(y-t).
    def jac(X):
        a,b,c=X.T
        J=np.zeros((len(a),3,6))
        J[:,:,:3]=np.eye(3)
        J[:,0,4]=c;J[:,0,5]=-b;J[:,1,3]=-c;J[:,1,5]=a;J[:,2,3]=b;J[:,2,4]=-a
        return J
    def system(v,ray,J):
        gap=(v[:,:2]-ray[:,:2]*v[:,2:])*F
        D=(J[:,:2]-ray[:,:2,None]*J[:,2:])*F[:,None]
        s=np.maximum(v[:,2],.15)
        weight=1./(s*s+np.sum(gap**2,axis=1)/2.25)
        return (np.einsum('ijk,ijl,i->kl',D,D,weight),np.einsum('ijk,ij,i->k',D,gap,weight))
    jy=jac(y)
    for k in range(5):
        d=x@R.T+t;q=(y-t)@R
        H,g=system(d,Y[train],jac(d))
        H2,g2=system(q,X[train],-R.T@jy)
        step=np.linalg.solve(H+H2+np.eye(6)*1e-4,-g-g2)
        r=Rotation.from_rotvec(step[3:]).as_matrix()
        R=r@R;t=r@t+step[:3]
    test=~train
    def error(p,ref):
        return np.linalg.norm((p[:,:2]/np.maximum(p[:,2:],.1)-ref[:,:2])*F,axis=1)
    f=error((X[test]*z[test,None])@R.T+t,Y[test])
    b=error(((Y[test]*h[test,None])-t)@R,X[test])
    return np.hypot(f,b)/np.sqrt(2.)

def evaluate(archive,ds,batch):
    traces={}
    for variant in ['Z','Inv']:
        traces[variant]=np.loadtxt(io.BytesIO(archive.read(f'c{batch}/{ds}-single{variant}/offset.txt')))
    rows=[]
    for i,j,R,K,A,B,r,s in data(ds):
        valid=(r>0)&(s>0)
        if valid.sum()<40:continue
        X=rays(A[valid],K);Y=rays(B[valid],K)
        z,h=1/r[valid],1/s[valid]
        est={}
        for name,a in traces.items():
            n=np.searchsorted(a[:,0],i)-1
            est[name]=a[n,1] if n>=0 else 0.
        for key in ['Raw','Z','Inv','Minus10cm','Plus10cm']:
            def apply(v):
                if key=='Inv':return 1/(1/v+est[key])
                return v+{'Raw':0.,'Z':est['Z'],'Minus10cm':-.10,'Plus10cm':.10}[key]
            zz,hh=apply(z),apply(h)
            assert min(zz.min(),hh.min())>0.
            fit=np.arange(len(X))%2==0
            e=np.concatenate([predict(X,Y,zz,hh,np.diag(K)[:2],R,mask) for mask in (fit,~fit)])
            assert np.isfinite(e).all()
            rows.append([ds,i,j-i,key,len(e),np.median(e),np.mean(np.log1p(e**2)),(e<2).mean()])
    return rows
if __name__=='__main__':
    rows=[]
    with zipfile.ZipFile(sys.argv[1]) as archive:
        for i,k in enumerate(['grass2','grass1','rough'],21):
            rows.extend(evaluate(archive,k,i))
    with open('rgbd_pairs.csv','w') as stream:
        w=csv.writer(stream);w.writerow(['ds','frame','lag','method','tracks','pixel_median','log_loss','within_2px']);w.writerows(rows)
    with open('rgbd_validation.csv','w') as stream:
        w=csv.writer(stream);w.writerow(['ds','lag','method','pairs','tracks','median_px','mean_loss','delta_loss','low95','high95','fraction2'])
        rng=np.random.default_rng(16)
        for k in ['grass2','grass1','rough']:
            for lag in (1,4):
                base=np.array([r[6] for r in rows if r[0]==k and r[2]==lag and r[3]=='Raw'])
                for method in ['Raw','Z','Inv','Minus10cm','Plus10cm']:
                    a=np.array([[r[1],*r[4:]] for r in rows if r[0]==k and r[2]==lag and r[3]==method])
                    t,n,med,loss,good=a.T
                    # Paired cluster bootstrap by contiguous 10s blocks.
                    ids=(t//100).astype(int);v=loss-base
                    unique=np.unique(ids);sums=np.bincount(ids,weights=v)[unique];counts=np.bincount(ids)[unique]
                    ix=rng.integers(len(unique),size=(3000,len(unique)))
                    lo,hi=np.percentile(sums[ix].sum(1)/counts[ix].sum(1),[2.5,97.5])
                    w.writerow([k,lag,method,len(n),int(n.sum()),np.median(med),np.mean(loss),np.mean(v),lo,hi,np.mean(good)])
