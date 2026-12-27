"""Exploratory diagnostics only. Predict translation sensitivity before seeing corrected positions or labels."""
from reproduce import *
from transport import velocity,norm,measured,rms
from signals import save
from scipy.spatial.transform import Rotation as R,Slerp
from scipy.stats import spearmanr
def system(rows,K,D,i):
    A=[];b=[];f=K.diagonal()[:2]
    for j,k,U,S in [(i,i+1,D.T,-D.T),(i+1,i,D,np.eye(3))]:
        a=rows[(rows[:,0]==j)&(rows[:,1]==k)]
        X=((a[:,2:4]-K[:2,2])/f)@U[:,:2].T+U[:,2]
        M=np.empty((len(a),2,3))
        M[:,:,:2]=np.diag(f)
        M[:,:,2]=K[:2,2]-a[:,4:6]
        A.append((M@S)*a[:,6,None,None]);b.append(-np.einsum('ijk,ik->ij',M,X))
    return np.vstack(A),np.vstack(b)
def predict_step(a,lag,h):
    g=measured(a,lag*0).as_matrix();m=measured(a,lag).as_matrix()
    C=a['T'][:3,:3];L=a['T'][:3,3]
    steps=velocity(h['init']);obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    out=np.full_like(steps,np.nan)
    for i in np.flatnonzero(h['valid']):
        q=C.T@(steps[i]-L+g[i]@L)
        A,b=system(obs[i//2],a['K'],C.T@g[i]@C,i%2)
        B,c=system(obs[i//2],a['K'],C.T@m[i]@C,i%2)
        e=b-A@q
        w=1/(1+(A*A).sum((1,2))/1000)/(1+(e*e).sum(1)/2.25)
        H=np.einsum('ijk,ijl,i->kl',A,A,w)
        rhs=np.einsum('ijk,ij,i->k',A,c-B@q-e,w)+np.einsum('ijk,ij,i->k',B-A,e,w)
        out[i]=C@np.linalg.solve(H,rhs)-(m[i]-g[i])@L
    return out
def one(n):
    a=observations(n);t=a['t']
    a0=stored(n,False)
    lag=delay(t,a['stamps'],a['rates'],np.load(f'optical/{n}.npz')['pnp'][:,:3])[:,0]
    pred=predict_step(a,lag,a0)
    a1=stored(n,True)
    gt=a['gt']
    Q=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
    p=np.stack([np.interp(t,gt[:,0],c) for c in gt[:,1:4].T],axis=1)
    true_step=Q[:-1].inv().apply(np.diff(p,axis=0))
    keep=(t[:-1]>=gt[0,0])&(t[1:]<=gt[-1,0])&a0['valid']&a1['valid']
    Z,Y=[velocity(h['init'])-true_step for h in (a0,a1)]
    delta=Y-Z
    x=pred[keep];z=Z[keep];y=Y[keep];actual=delta[keep]
    frac=np.sum((x-actual)**2)/np.sum(actual**2)
    beta=-(x*z).sum()/(x*x).sum()
    ratio=spearmanr(norm(x),norm(z)).statistic
    # Positive projection implies the predicted increment is helpful.
    stats=[]
    for j,idx in enumerate([np.arange(len(z))]+list(np.array_split(np.argsort(norm(x)),4))):
        rmsmm=lambda a:rms(norm(a[idx]))*1000
        stats.append(dict(route=n,quartile=j,count=len(idx),pred_mm=rmsmm(x),actual_mm=rmsmm(actual),base_mm=rmsmm(z),online_mm=rmsmm(y),one_step_mm=rmsmm(z+x),better=(norm(z[idx])>norm(y[idx])).mean(),rho=ratio,approx_error=frac**.5,beta=beta))
    # Sum errors in reference world axes. Use full contiguous windows only.
    windows=[]
    for size in (1,2,5,10,20,40,80):
        q=Q[:-1];valid=np.convolve(keep.astype(int),np.ones(size),'valid')==size
        if not valid.any():continue
        def block(v):
            u=np.vstack([np.zeros((1,3)),q.apply(np.nan_to_num(v)).cumsum(0)])
            return (u[size:]-u[:-size])[valid]
        pre,post,change=map(lambda d:rms(norm(block(d)))*1e3,(Z,Y,delta))
        windows.append(dict(route=n,frames=size,seconds=np.median(t[size:]-t[:-size]),windows=valid.sum(),base_mm=pre,online_mm=post,pct=100*(post/pre-1),delta_mm=change,relative_to_white=change/(rms(norm(actual))*1e3*np.sqrt(size))))
    return stats,windows
if __name__=='__main__':
    d=[];w=[]
    for n in FOUR+SPOT+NEW:
        if n in NEW and not Path(f'held/{n}.csv').exists():continue
        x,y=one(n);d+=x;w+=y
        print(n,[(k,round(float(x[0][k]),4))for k in ('rho','approx_error','beta')],np.round([r['pct']for r in y],2),flush=True)
    save('step_predict.csv',d);save('step_horizon.csv',w)
