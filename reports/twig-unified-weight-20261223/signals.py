from local_fit import *
from concurrent.futures import ProcessPoolExecutor
ROUTES=['m3ed','summer','winter','rosario','klt-spot_easy','klt-spot_hard','klt-long','klt-ponds','klt-sand','klt-m3ed','park','garden']
def med(v,ok):
    b=np.sort(np.where(ok,v,np.inf),axis=1)
    count=ok.sum(1);idx=np.arange(len(count))
    return (b[idx,count//2]+b[idx,(count-1)//2])*.5
def estimate(o,s,t,K,R,size):
    f=K[0,0];pp=K[:2,2]
    key=s*10000+t
    nn=np.empty((len(o),16),np.int32)
    order=np.argsort(key,kind='stable')
    for ii in np.split(order,np.where(np.diff(key[order]))[0]+1):
        tree=cKDTree(o[ii,2:4])
        _,idx=tree.query(o[ii,2:4],17,distance_upper_bound=60)
        assert np.all(idx[:,0]==np.arange(len(ii)))
        nn[ii]=np.r_[ii,-1][idx[:,1:]]
    ret=np.zeros((len(o),6),np.float32)
    active=np.flatnonzero((nn>=0).sum(1)>=5)
    for k in range(0,len(active),3072):
        sel=active[k:k+3072];idx=nn[sel];r=o[sel];rot=(R[t[sel]].inv()*R[s[sel]]).as_matrix()
        pos=o[idx,2:4];cent=r[:,2:4];targets=o[idx,4:6]
        geo=(rot,np.c_[r[:,6],o[idx,6]],np.concatenate([cent[:,None],pos],axis=1),f,pp)
        pred,scatter,lev,ok,den,fit,w=solve_local('depth',pos-cent[:,None],targets,idx>=0,cent,geo,size)
        base=w[:,:,:2]/np.maximum(.05,w[:,:,2:])*f+pp
        u=np.concatenate([pred[:,None,:],fit],axis=1)-base
        mag=norm(u);unit=u/np.maximum(1.e-10,mag[:,:,None])
        error=np.concatenate([r[:,None,4:6],targets],axis=1)-np.concatenate([pred[:,None,:],fit],axis=1)
        along=abs(dot(error,unit));cross=abs(dot(error,unit[:,:,::-1]*[1,-1]))
        valid=(idx>=0)&(den[:,1:]>.1)&(mag[:,1:]>=1)
        ok&=(mag[:,0]>=1)&(valid.sum(1)>=5)&(w[:,0,2]>.05)
        selected=sel[ok]
        if len(selected)==0:continue
        sigma_u=med(cross[ok,1:],valid[ok])/.67448975
        sigma_p=med(along[ok,1:],valid[ok])/.67448975
        # Magnitude of the Jacobian of projection with respect to inverse depth.
        sens=mag*w[:,:,2]/(geo[1]*np.maximum(.05,den))
        slope=med(abs(sens[ok,1:]),valid[ok])
        ret[selected]=np.c_[sigma_u,sigma_p,slope,cross[ok,0],along[ok,0],abs(sens[ok,0])]
    assert np.isfinite(ret).all()
    return ret
def build(n):
    a=np.load('data/'+n+'.npz');o=a['obs']
    if n.startswith('klt'):
        t=a['init'][:,0];cuts=np.r_[0,a['cut']];keys=np.arange(len(cuts)-1)*2
    else:
        t=a['main_native'][:,0];cuts=a['cuts'];keys=a['keys']
    start=np.repeat(keys,np.diff(cuts));st=a['stamps']
    keep=(start+2<len(t))&(t[np.minimum(start,len(t)-1)]>=st[0])&(t[np.minimum(start+2,len(t)-1)]<=st[-1]+.04)
    lo,hi=np.where(keep)[0][[0,-1]]
    ii=start[keep]
    left=ii.min();right=ii.max()+3
    rot=integrate(t[left:right],st,a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    x=o[keep].astype(float)
    size={'garden':(640,480),'park':(640,480),'rosario':(672,376)}.get(n,(640,400))
    obs=estimate(x,ii+x[:,0].astype(int)-left,ii+x[:,1].astype(int)-left,a['K'],rot,size)
    z=np.zeros((len(o),6),np.float32);z[keep]=obs
    np.save('features/'+n,z)
    q=obs[:,2]>0
    print(n,len(o),q.mean(),np.median(obs[q],axis=0),flush=True)
if __name__=='__main__':
    Path('features').mkdir(exist_ok=True)
    with ProcessPoolExecutor(3) as pool:list(pool.map(build,sys.argv[1:] or ROUTES))
