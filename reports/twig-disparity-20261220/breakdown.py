from experiment_offset import *
from scipy.spatial.transform import Rotation
def diagnostics(n):
    a=load(n); ix,i=e.pairs(a['live'][:,0],a['gt']); t=a['live'][ix,0]; g=a['gt'][i,1:4]
    def positions(tag):
        p=np.load('runs/'+n+'-'+tag+'.npz')['p'][ix]
        return e.align(p[:,1:4]+Rotation.from_quat(p[:,4:8]).apply(a['lever']),g)
    b,s,h=map(positions,('observer','soft','veryStrong'))
    q=np.load('runs/'+n+'-soft.npz')['trace'];z=sequence(n)
    valid=np.max(z[:,1:],axis=1)>-90
    ok=(np.cumsum(valid)-np.r_[0,np.cumsum(valid)][np.searchsorted(z[:,0],z[:,0]-10)])>=4
    L=np.loadtxt('lidar-'+n+'.csv',delimiter=',',skiprows=1)
    u=L[:,0];ks=np.searchsorted(q[:,0],u+1e-6)-1
    mask=(ks>=0)&(u<=q[-1,0])&ok[ks]
    for sign in (-1,1):
        m=mask&(q[ks,2]*sign>0)
        if m.any():print(n,sign,m.sum(),np.median(L[m,1]),np.median(q[ks[m],1]))
    if n=='sand':
        print('endpoints',*[np.linalg.norm(x[-1]-x[0]) for x in (g,b,s,h)])
        ll=lambda x:np.linalg.norm(np.diff(x,axis=0),axis=1).sum()
        for x,y in [(0,60),(60,90),(90,156)]:
            j=(t>=x)&(t<y);k=(q[:,0]>=x)&(q[:,0]<y)&ok
            print('length',x,ll(g[j]),*[100*(ll(v[j])/ll(g[j])-1) for v in (b,s,h)],'b,LiDAR',np.median(q[k,1]),np.median(L[(u>=x)&(u<y),1]))
        np.savez_compressed('sand-diag.npz',t=t,g=g,b=b,s=s,h=h,q=q,ok=ok,L=L)
if __name__=='__main__':
    for n in runs:
        if not Path('lidar-'+n+'.csv').exists():
            a=lid(n)
            np.savetxt('lidar-'+n+'.csv',np.c_[a[:,0]*.12+(216 if n=='city' else 0),a[:,1:]],delimiter=',',header='seconds,b_px,d_px',comments='')
        diagnostics(n)
