"""Diagnostic matched depth substitution on separately tracked sparse LiDAR pixels."""
from track_weight import motion_weights
from angles import *
from diagnose import reference,parts
from replay import save
def one(n):
    D,K,T,C,t,obs=setup(n)
    G,pos,up,good=reference(n,t)
    cam=G*C;pos=pos+G.apply(T[:3,3])
    source=np.load('inputs/'+n+'-lidar.npz')['rows']
    pre=np.load('inputs/'+n+'-ref.npz')['pre']
    rot=R.from_quat(pre[:,4:]);cam0=rot*C
    p=pre[:,1:4]+rot.apply(T[:3,3])
    rows=[]
    for v in np.split(source,np.flatnonzero(np.any(np.diff(source[:,:2],axis=0)!=0,axis=1))+1):
        i,j=v[0,:2].astype(int);k=min(i,j)
        if not (good[i] and good[j]) or len(v)<20:continue
        U=camera_rotation(t[k],t[k+1],D['stamps'],D['rates'],T)
        if U is None:continue
        if i>j:U=U.T
        a=v[:,:7].copy();a[:,6]=v[:,6]/FB[n]
        w,e=motion_weights(a[:,2:4],a[:,4:6],a[:,6],K,U,cam0[j].inv().apply(p[i]-p[j]),FB[n])
        err0=parts(a,K,cam[j].inv()*cam[i],cam[j].inv().apply(pos[i]-pos[j]))[0][:,4]
        a[:,6]=v[:,7]/FB[n]
        err1=parts(a,K,cam[j].inv()*cam[i],cam[j].inv().apply(pos[i]-pos[j]))[0][:,4]
        rows.append(np.c_[np.full(len(v),abs(v[0,-1])),w,abs(e),err0,err1,abs(v[:,6]-v[:,7])])
    data=np.vstack(rows)
    out=[]
    for label,valid in [('all',np.ones(len(data),bool)),('sync',data[:,0]<.010)]:
        sub=data[valid];q=np.argsort(sub[:,2]);z=len(q)//4
        if not z:continue
        for group,idx in [('all',q),('high',q[-z:]),('low',q[:z])]:
            u=sub[idx]
            out.append(dict(route=n,sample=label,group=group,n=len(u),weight=np.median(u[:,1]),res=np.median(u[:,2]),stereo=np.median(u[:,3]),lidar=np.median(u[:,4]),difference=np.median(u[:,5]),improved=np.mean(u[:,4]<u[:,3])))
    return out
if __name__=='__main__':save('sparse_depth.csv',sum(map(one,ROUTES[:4]),[]))
