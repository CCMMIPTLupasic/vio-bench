from probe import *
from gravity import _unit
def decompose(a,p):
 from analyze_run import pairs
 j,i=pairs(p[:,0],a['gt'])
 y=a['gt'][i,1:4];x=p[j,1:4]+Rotation.from_quat(p[j,4:]).apply(a['lever'])
 u,_,v=np.linalg.svd(np.einsum('ij,ik->jk',x-x.mean(0),y-y.mean(0)))
 u[:,-1]*=np.sign(np.linalg.det(u@v))
 f=u@v
 up=prep(a,p)[0][-1];up=up/np.linalg.norm(up)
 d=(x-x.mean(0))@f-(y-y.mean(0))
 z=d@(up@f)
 return np.round(up@f,3),round(np.mean(z**2)**.5,4),round((np.mean(norm(d)**2)-np.mean(z**2))**.5,4)
def rotate(y,q):
 p=apply(y,q)
 return p
def test(n):
 a=inputs(n);x=a['raw'];p,y=publish(a,x); r=Rotation.from_quat(x[:,4:])
 print(n,'up/vert/flat',*decompose(a,p))
 g=Rotation.from_quat(a['gyro'])
 e=g*r.inv()
 v=prep(a,x)[0][-1];up=v/np.linalg.norm(v)
 u=x[:,0]
 drift=(r[0]*g[0].inv()*e).as_rotvec()
 start=a['edges'][24,0] if len(a['edges'])>24 else 0
 print('drift gyro',round(u[start]-u[0],1),np.round((drift[-1]-drift[start])*57,2),'up',up.round(3))
 for window in (1,3,7,15,30):
    d=np.zeros((len(e),3))
    for k in range(1,len(x)):
        d[k]=np.exp(-(u[k]-u[k-1])/window)*(d[k-1]+(e[k-1].inv()*e[k]).as_rotvec())
    yaw=(d@up)[:,None]*up
    horiz=d-yaw
    values=[]
    for rot in [horiz,-horiz,yaw,-yaw]:
        q=rotate(x,rot); out,_=publish(a,q)
        values.append(round(metric(a,out),4))
    print(window,*values,flush=True)
if __name__=='__main__':
 for n in DS:test(n)
