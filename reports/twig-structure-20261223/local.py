"""Estimate local motion from contemporaneous neighbours, without the centre target."""
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from tools.native_joint.motion_bias import integrate
from pathlib import Path
import sys
names=dict(sand='Sand',ponds='Ponds Short',long='Ponds Long',m3ed='Tree Tunnel',spot_easy='Spot Easy',spot_hard='Spot Hard')
def norm(v):return np.linalg.norm(v,axis=-1)
def dot(a,b):return np.sum(a*b,axis=-1)

def neighbors(points,obs,k=16,radius=60):
    # Precompute all local candidates using only their source coordinates.
    ids,t=obs[:,:2].astype(int).T
    main=np.flatnonzero(points[ids,4]>0)
    active=np.full((len(points),t.max()+1),-1,np.int32)
    active[ids,t]=np.arange(len(ids))
    cand={}
    for s in np.unique(points[:,0]):
        g=np.where(points[:,0]==s)[0];x=points[g,1:3]
        tree=cKDTree(x)
        for j in np.where(points[g,4]>0)[0]:
            h=np.array(tree.query_ball_point(x[j],radius))
            h=h[h!=j];cand[g[j]]=g[h[np.argsort(norm(x[h]-x[j]),kind='stable')]]
    C=np.full((len(points),max(k,max(map(len,cand.values())))),-1,np.int32)
    for i,ls in cand.items():C[i,:len(ls)]=ls
    idx=C[ids[main]]
    nbr=active[idx,t[main,None]]
    valid=(idx>=0)&(nbr>=0)
    small=(valid & (points[idx,4]>0)).sum(1)
    ind=np.argsort(~valid,axis=1,kind='stable')[:,:k]
    nn=np.take_along_axis(np.where(valid,nbr,-1),ind,axis=1)
    return main,nn,small

def solve_local(kind,x,y,good,center,geo=None):
    """Batched origin prediction. x = neighbour source offset. y = neighbour target in px.
    Return prediction, residual scale, leverage proxy and normalized centre discrepancy.
    No measured centre target is an input to the fit.
    """
    n,k=good.shape
    if kind=='depth':
        rot,rho,source,focus,pp=geo
        def rays(v):return np.concatenate([(v-pp)/focus,np.ones((*v.shape[:-1],1))],axis=-1)
        w=np.einsum('nij,nkj->nki',rot,rays(source))
        u=rays(y)
        J=np.zeros((n,k,2,3));J[:,:,0,0]=1;J[:,:,1,1]=1;J[:,:, :,2]=-u[:,:,:2]
        J*=rho[:,1:,None,None]*focus
        b=(w[:,1:,2:]*u[:,:,:2]-w[:,1:,:2])*focus
        def project(p):
            z=w+p[:,None,:]*rho[:,:,None]
            return z[:,:,:2]/np.maximum(.05,z[:,:,2:])*focus+pp,z[:,:,2]
    else:
        pivot=(y*good[:,:,None]).sum(1)/good.sum(1)[:,None]
        b=y-pivot[:,None,:]
        h=kind=='hom'
        J=np.zeros((n,k,2,8 if h else 6))
        X=np.concatenate([np.ones((n,k,1)),x/40],axis=2)
        J[:,:,0,:3]=X;J[:,:,1,3:6]=X
        if h:J[:,:,:,6:]=-b[:,:,:,None]/40*X[:,:,None,1:]
        def project(p):
            den=1+(np.einsum('nki,ni->nk',X[:,:,1:],p[:,6:])/40 if h else np.zeros((n,k)))
            # b = (A x + offset) / (1 + h' x)
            num=np.einsum('nki,nli->nkl',X,p[:,:6].reshape(n,2,3))
            return num/np.maximum(.05,den[:,:,None])+pivot[:,None,:],den
    weights=good.astype(float)
    for step in range(3):
        JT=(J*weights[:,:,None,None]).reshape(n,2*k,-1).swapaxes(1,2)
        H=np.einsum('nik,nkj->nij',JT,J.reshape(n,2*k,-1))
        M=np.linalg.inv(H+np.eye(H.shape[-1])*1.e-8)
        beta=np.einsum("nik,nk->ni",M,np.einsum("nik,nk->ni",JT,b.reshape(n,2*k)))
        assert np.isfinite(beta).all()
        if kind=='depth':
            out,den=project(beta);fit=out[:,1:];pred=out[:,0]
            Q=np.zeros((n,2,3));Q[:,0,0]=1;Q[:,1,1]=1;Q[:,:,2]=-(pred-pp)/focus
            Q*=rho[:,0,None,None]*focus/np.maximum(.05,den[:,0,None,None])
            lev=np.einsum("nik,nkj,nij->n",Q,M,Q)*.5
            sane=den[:,0]>.1
        else:
            fit,den=project(beta);pred=beta[:,[0,3]]+pivot
            lev=.5*(M[:,0,0]+M[:,3,3])
            sane=np.all(~good|(den>.1),axis=1)
        residual=norm(fit-y)
        z=np.sort(np.where(good,residual,np.inf),axis=1)
        m=good.sum(1);row=np.arange(n)
        sigma=(z[row,m//2]+z[row,(m-1)//2])*.5
        weights=good/(1+(residual/np.maximum(.5,1.5*sigma[:,None]))**2)
    ok=sane&(lev<1)&(lev>0)&np.all((pred>0)&(pred<[640,400]),axis=1)
    return pred,sigma,lev,ok,den[:,0] if kind=="depth" else np.ones(n)

def model(kind,a,ix,nn,gyro):
    P=a['points'];o=a['obs']
    ids=o[:,0].astype(int)
    ok=nn>=0
    if kind=='depth':ok&=(P[ids[nn],3]>0)&(P[ids[ix],3,None]>0)
    usable=np.flatnonzero(ok.sum(1)>=(7 if kind=='hom' else 5))
    result=np.full((len(ix),6),np.nan)
    for start in range(0,len(usable),2048):
        u=usable[start:start+2048]
        mid=ids[ix[u]];adj=nn[u]
        x=P[ids[adj],1:3];y=o[adj,2:4];cent=P[mid,1:3]
        info=None
        if kind=='depth':
            s=P[mid,0].astype(int);t=o[ix[u],1].astype(int)
            R=(gyro[t].inv()*gyro[s]).as_matrix()
            info=(R,np.c_[P[mid,3],P[ids[adj],3]],np.concatenate([cent[:,None],x],axis=1),a['K'][0,0],a['K'][:2,2])
        pred,sig,lev,valid,den=solve_local(kind,x-cent[:,None],y,ok[u],cent,info)
        d=norm(pred-o[ix[u],2:4])
        score=d/np.sqrt((.5**2+sig**2)*(1+lev))
        result[u[valid]]=np.c_[pred,sig,lev,score,den][valid]
    return result

def process(n):
    a=dict(np.load('inputs/'+n+'.npz'))
    gyro=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    ix,nn,small=neighbors(a['points'],a['obs'])
    out=dict(ix=ix,nn=nn,small=small)
    for kind in ('depth',):
        out[kind]=model(kind,a,ix,nn,gyro)
        print(n,kind,len(ix),np.isfinite(out[kind][:,0]).sum(),flush=True)
    np.savez_compressed('calc/'+n,**out)
if __name__=='__main__':
    Path('calc').mkdir(exist_ok=True)
    for n in sys.argv[1:] or [line.split(':')[0] for line in Path('clips.txt').read_text().split()]:process(n)
