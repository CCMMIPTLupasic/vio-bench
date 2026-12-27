"""Cross-check specific force, visual impulses and angular increments without GT."""
from contrast import *
def corr(x,y):
    # Use robust component-wise trimming at 98%, report ununcentred and centred data separately.
    def clamp(v):
        m=np.median(v,axis=0)
        return m+np.clip(v-m,-np.quantile(abs(v-m),.98,axis=0),np.quantile(abs(v-m),.98,axis=0))
    u,v=clamp(x),clamp(y)
    u-=np.mean(u,axis=0);v-=np.mean(v,axis=0)
    return (u.T@v)/np.maximum(1e-12,np.sqrt((u*u).sum(0)[:,None]*(v*v).sum(0)[None,:]))
def check(a):
    n=a['ds'];p=a['post'];t=p[:,0];s=a['stamps']
    q=R.from_quat(p[:,4:]);qq=R.from_quat(a['gyro'][:,:4])
    up=q.apply(-a['T'][:3,1])
    g=a['tilt'][-1,:3]/(t[-1]-t[0]);f=unit(g)
    Z=q.apply(a['T'][:3,2])
    angular=(q[:-1].inv()*q[1:]).as_rotvec();gyro=(qq[:-1].inv()*qq[1:]).as_rotvec()
    print(n,'g',round(float(np.linalg.norm(g)),2),'cos_cam_up',round(float(np.median(up@f)),2),'cam_Z',round(float(np.median(Z@f)),2),'linear median',np.round(np.median(a['acc'],axis=0),2),'gyro',np.round(corr(angular,gyro).diagonal(),2))
    rows=[]
    for sec in [.2,.5,1.]:
        i=np.arange(len(t));j=t.searchsorted(t+sec-.02);k=t.searchsorted(t+2*sec-.02)
        ok=(k<len(t))&(i<j)&(j<k)&(t>s[0]+1.)&(t<s[-1]-2*sec-1.)
        i,j,k=i[ok],j[ok],k[ok]
        def diff(u):return ((u[k]-u[j])/(t[k]-t[j])[:,None]-(u[j]-u[i])/(t[j]-t[i])[:,None])/((t[k]-t[i])*.5)[:,None]
        pose=p[:,1:4];pose2=a['native'][:len(t),1:4]
        m=q[j].inv()
        for source,P in [('post',pose),('native',pose2)]:
            v=m.apply(diff(P))@a['T'][:3,:3]
            for dt in np.arange(-.4,.41,.05):
                sim=dict(a,stamps=s+dt)
                _,J=integral(sim,p)
                # subtract global gravity estimate, project into camera x,y,z
                u=m.apply(diff(J)-g)@a['T'][:3,:3]
                M=corr(u,v)
                out=dict(ds=n,sec=sec,shift=round(float(dt),4),source=source,cos=float(np.median(up@f)),g=float(np.linalg.norm(g)),ax=np.std(u[:,0]),ay=np.std(u[:,1]),az=np.std(u[:,2]),vz=np.std(v[:,2]))
                out.update({f'c{i}{j}':M[i,j] for i in range(3) for j in range(3)})
                rows.append(out)
            if sec==.5 and source=='native':
                print('med',n,'corr',np.round([[rows[-9][f'c{i}{j}'] for j in range(3)] for i in range(3)],2),'ax,ay,az,vz',np.round([rows[-9][x] for x in ('ax','ay','az','vz')],2),'lagmaxZ',max([(round(float(w['c22']),3),w['shift']) for w in rows[-17:]]),flush=True)
    write('sensor-'+n+'.csv',rows)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in sys.argv[1:]:check(source(root.parent,n))
