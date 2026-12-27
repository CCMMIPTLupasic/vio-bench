from angular import *
import sys,cv2
cv2.setNumThreads(1)
def estimate(rows,K):
    if len(rows)<20:return None
    xyz=np.c_[(rows[:,2:4]-K[:2,2])/np.diag(K)[:2],np.ones(len(rows))]/rows[:,6,None]
    pix=rows[:,4:6].copy()
    try:
        ok,r,t,idx=cv2.solvePnPRansac(xyz,pix,K,None,iterationsCount=60,reprojectionError=1.5,confidence=.995,flags=cv2.SOLVEPNP_EPNP)
        if not ok or idx is None or len(idx)<max(16,.4*len(rows)):return None
        keep=idx[:,0]
        r,t=cv2.solvePnPRefineLM(xyz[keep],pix[keep],K,None,r,t)
        return Rotation.from_rotvec(r.ravel())
    except cv2.error:return None
def estimator(a,n):
    x=a['native'];t=x[:,0];T=a['T'][:3,:3]
    start=t.searchsorted(a['stamps'][0])
    gyro=integrate(t[start:],a['stamps'],a['rates'])
    native=Rotation.from_quat(x[:,4:])*Rotation.from_matrix(T)
    for k,raw in a['obs'].items():
        if k<start or k+2>=len(t):continue
        d=t[k+2]-t[k]
        if np.linalg.norm(x[k+2,1:4]-x[k,1:4])<=.15*d:continue
        u=(gyro[k-start].inv()*gyro[k+2-start]).as_rotvec()@T/d
        g=(native[k].inv()*native[k+2]).as_rotvec()/d
        r=raw.astype(float)
        for tag,mask in [('all',np.ones(len(r),bool)),('centre',np.linalg.norm((r[:,2:4]-a['K'][:2,2])/np.diag(a['K'])[:2],axis=1)<.70),('rim',np.linalg.norm((r[:,2:4]-a['K'][:2,2])/np.diag(a['K'])[:2],axis=1)>=.70)]:
            if n=='m3ed' and tag!='all':continue
            local=r[mask]
            for i,j,way in [(0,1,'forward'),(2,1,'reverse')]:
                step=j-i
                q=estimate(local[(local[:,0]==i)&(local[:,1]==j)],a['K'])
                if q is None:continue
                h=estimate(local[(local[:,0]==j)&(local[:,1]==j+step)],a['K'])
                if h is None:continue
                m=h*q
                if way=='forward':m=m.inv()
                v=m.as_rotvec()/d
                yield dict(ds=n,t=t[k+2]-t[0],area=tag,direction=way,gx=u[0],gy=u[1],vx=v[0],vy=v[1],nx=g[0],ny=g[1])
def summarize(data):
    for tag in ('all','centre','rim'):
        for way in ('forward','reverse'):
            subset=[r for r in data if r['area']==tag and r['direction']==way]
            for end in (100,1.e5):
                use=[r for r in subset if r['t']<=end]
                if len(use)<25:continue
                row=dict(ds=use[0]['ds'],area=tag,direction=way,until=end,N=len(use))
                for ax in 'xy':
                    x=np.array([r['g'+ax] for r in use])
                    for name in ['v','n']:
                        y=np.array([r[name+ax] for r in use])
                        row[name+ax],row[name+'sd'+ax]=_fit(x,y-x)
                yield row
if __name__=='__main__':
    from tools.native_joint.turn_gain import _fit
    n=sys.argv[1]
    cv2.setRNGSeed(123)
    data=list(estimator(load(n,'main'),n));save('klt-'+n+'.csv',data)
    rows=list(summarize(data));save('check-'+n+'.csv',rows)
    for r in rows:
        if r['until']>100:
            print(n,r['area'],r['direction'],r['N'],*[round(100*r[k],2) for k in ['vx','vy','vsdy','ny']],flush=True)
