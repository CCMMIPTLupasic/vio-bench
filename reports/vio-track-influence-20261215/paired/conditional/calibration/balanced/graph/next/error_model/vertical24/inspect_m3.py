from gravity import *
from scipy.spatial.transform import Slerp
def angles(a):
    t=a['y'][:,0];truth=a['gt']
    q=Slerp(truth[:,0],R.from_quat(truth[:,4:]))(t)
    p=np.stack([np.interp(t,truth[:,0],col) for col in truth[:,1:4].T],axis=1)
    z=prep(a);y=a['post'];post=R.from_quat(y[:,4:]);gyro=R.from_quat(a['gyro'][:,:4])
    F=cum((q[:-1]*post[:-1].inv()).apply(np.diff(z['I'],axis=0)))
    zt=dict(z,y=np.c_[t,p,q.as_quat()],I=F,cache={})
    g,valid,v,m=window(zt,5.,.5,'visual')
    orig,_,_,_=window(z,5.,.5,'visual')
    d=solve(z,speed=1.e6,cap=.3,frame='visual')
    dg=solve(z,speed=1.e6,cap=.3,frame='gyro')
    up=unit(g[valid].mean(0))
    def diff(r):
        dr=q*r.inv();return np.degrees((dr*dr[0].inv()).as_rotvec())
    return t,v,g,valid,m,up,dict(pre=diff(R.from_quat(a['pre'][:,4:])),post=diff(post),gyro=diff(gyro),gravity=diff(R.from_rotvec(d)*post),rot=diff(R.from_rotvec(dg)*post))
if __name__=='__main__':
    a=load('m3ed')
    t,v,g,ok,m,up,trace=angles(a)
    print('up',up)
    print('t v m g-tilt-x g-tilt-z  ',' '.join(trace))
    for k in range(0,len(t),80):
        j=np.arange(k,min(k+80,len(t)));j=j[ok[j]]
        if len(j):
            print('%3d %4.1f %.3f'%(t[k],v[j].mean(),m[j].mean()),' '.join(str(x[j].mean(0)[[0,2]].round(2)) for x in [np.degrees(np.cross(g,up)),*trace.values()]))
    for k,r in trace.items():
        print(k,np.std(r[ok],axis=0))
