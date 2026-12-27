from blend import *
for n in e.routes:
    fn=folder_out/(n+'-half.npz')
    if not fn.exists():continue
    a=load(n);u=np.load(fn)['trace']
    t=u[:,0];t=t-t[0];rate=np.rad2deg(u[:,1]);d=np.rad2deg(u[:,2]);w=u[:,3];v=np.rad2deg(u[:,4])
    vel=e.norm(np.diff(a['post'][:,1:4],axis=0))/np.diff(a['post'][:,0])
    print(n,'peak correction, final',round(max(abs(v)),3),round(v[-1],3),'rate percentiles',np.round(np.percentile(abs(rate),[50,90,98]),1),'steps active',sum(w>.25),'speed',np.round(np.percentile(vel,[50,90,98]),2))
    if n in ('sand','park','garden'):
        for i in np.arange(0,max(t),10):
            g=(t>=i)&(t<i+10)
            if np.mean(w[g])>.035:
                print(i,np.round([vel[g].mean(),rate[g].mean(),d[g].mean(),w[g].mean(),v[g][-1]],3))
