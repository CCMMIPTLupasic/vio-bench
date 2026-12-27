from local import *
from scipy.spatial import cKDTree
def packet_local(rows,K,rot,s,t):
    # same frame pair, exclude centre in the source camera
    key=s*10000+t
    nn=np.empty((len(rows),16),int)
    order=np.argsort(key,kind='stable')
    for ii in np.split(order,np.where(np.diff(key[order]))[0]+1):
        tree=cKDTree(rows[ii,2:4])
        _,idx=tree.query(rows[ii,2:4],17,distance_upper_bound=60)
        assert np.all(idx[:,0]==np.arange(len(ii)))
        nn[ii]=np.r_[ii,-1][idx[:,1:]]
    valid=(nn>=0).sum(1)>=5
    cross=np.zeros(len(rows));score=np.zeros(len(rows));available=np.zeros(len(rows),bool)
    f=K[0,0];pp=K[:2,2]
    all_sel=np.where(valid)[0]
    for start in range(0,len(all_sel),2048):
        sel=all_sel[start:start+2048]
        idx=nn[sel];r=rows[sel];R=(rot[t[sel]].inv()*rot[s[sel]]).as_matrix()
        pos=rows[idx,2:4];cent=r[:,2:4]
        geo=(R,np.c_[r[:,6],rows[idx,6]],np.concatenate([cent[:,None],pos],axis=1),f,pp)
        pred,scatter,lev,ok,_=solve_local('depth',pos-cent[:,None],rows[idx,4:6],idx>=0,cent,geo)
        xr=np.einsum('nij,nj->ni',R,np.c_[(cent-pp)/f,np.ones(len(r))])
        base=xr[:,:2]/np.maximum(.05,xr[:,2:])*f+pp
        u=pred-base
        ok&=(norm(u)>=1)&(xr[:,2]>.05)
        normal=u[:,::-1]*[1,-1]/np.maximum(1.e-10,norm(u)[:,None])
        val=dot(normal,r[:,4:6]-base)
        cross[sel[ok]]=val[ok]
        score[sel[ok]]=val[ok]**2/(.7**2+lev[ok]*scatter[ok]**2)
        available[sel[ok]]=True
    return dict(cross=cross,weight=1/(1+score),available=available)
if __name__=='__main__':
    a=dict(np.load('observer/data/m3ed.npz'))
    R=integrate(a['main_native'][:,0],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    start=np.repeat(a['keys'],np.diff(a['cuts']))
    s=start+a['obs'][:,0].astype(int);t=start+a['obs'][:,1].astype(int)
    ok=start+2<len(R)
    g=packet_local(a['obs'][ok].astype(float),a['K'],R,s[ok],t[ok])
    print(np.mean(g['available']),np.mean(g['weight']))
    np.savez_compressed('observer/data/local.npz',**{k:np.pad(v,(0,len(s)-len(v))) for k,v in g.items()})
