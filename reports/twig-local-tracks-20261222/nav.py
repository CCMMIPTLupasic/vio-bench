from common import *
from axes import Slerp
from graph import solve
from ape_metric import align,rms
def nav(n,window=30,extra=None):
    a=load(n);g=a['gt'];K=a['K'];T=a['T'];clock=a['time']
    mask=(a['rho']>0)&(a['age']<=window)
    s,t=a['s'][mask],a['t'][mask]
    pairs,ix,count=np.unique(np.c_[s,t],axis=0,return_inverse=True,return_counts=True)
    ix=ix.ravel()
    enough=count>=3;keep=enough[ix]
    mask[mask]=keep
    i,j=pairs[enough].T
    ix=(np.cumsum(enough)-1)[ix[keep]]
    from scipy.sparse.csgraph import connected_components
    from scipy.sparse import csr_matrix
    nc,labels=connected_components(csr_matrix((np.ones(len(i)),(i,j)),shape=(len(clock),len(clock))),directed=False)
    subset=labels==np.bincount(labels).argmax()
    edges=subset[i]&subset[j]
    mask[mask]=edges[ix]
    ix=(np.cumsum(edges)-1)[ix[edges[ix]]]
    index=np.cumsum(subset)-1
    i,j=index[i[edges]],index[j[edges]]
    gyro=integrate(clock,a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    gyro=gyro[subset];clock=clock[subset]
    body=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(clock)
    gt=np.column_stack([np.interp(clock,g[:,0],v)for v in g[:,1:4].T])+body.apply(T[:3,3])
    f=np.diag(K)[:2]
    def rays(v):return np.c_[(v-K[:2,2])/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]));y=rays(a['target'][mask])
    rho=a['rho'][mask]
    variants={'klt':np.ones(len(x))}
    for key,v in scores(a).items():
        variants[key]=1/(1+(v[mask]/2)**2)
    variants['fb']=1/(1+(a['fb'][mask]/.25)**2)
    if extra is not None:variants=extra(a,mask,ix)
    rows=[]
    for key,w in variants.items():
        p,it,step=solve(i,j,len(clock),ix,x,y,gyro,rho,f,w)
        q=align(p,gt)
        delta=q-gt
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        rpe=rms(delta[near[0]]-delta[near[1]])
        rows.append(dict(route=n,window=window,method=key,frames=len(clock),edges=len(i),N=len(x),mean_weight=w.mean(),ref=norm(np.diff(gt,axis=0)).sum(),ape=rms(delta),rpe=rpe,it=it,step=step))
        print(n,window,key,len(clock),len(x),round(rms(delta),5),it,flush=True)
    return rows
if __name__=='__main__':

    rows=[]
    for w in [30,9]:
        for n in names:
            rows+=nav(n,w);save('nav',rows)
