from tilt_probe import *
from vertical import unit
X=np.stack([np.interp(t,gt[:,0],gt[:,k]) for k in range(1,4)],axis=1)
ti=imu['stamps'];A=np.load('acc.npz')['m3ed']
j=np.where((ti>=t[0])&(ti<t[-1]))[0]
r=Slerp(t,G)(ti[j]);f=r.apply(A[j])
rot_rate=Rotation.from_quat(gt[:,4:8])
wr=(rot_rate[:-1].inv()*rot_rate[1:]).as_rotvec()/np.diff(gt[:,0])[:,None]
print('force world',np.mean(f,axis=0),'gyro bias',np.mean(imu['rates'],0)-np.mean(wr,0))
for i in range(0,len(t)-89,80):
 k=i+80
 v=(X[k+4]-X[k]-X[i+4]+X[i])/(t[i+4]-t[i])
 seg=(ti[j]>=t[i])&(ti[j]<t[k])
 g=f[seg].mean(0)-v/(t[k]-t[i])
 U0=(G[i]*(U[i].inv()*U[k])*G[k].inv()).as_rotvec()
 print(round(t[i],2),np.round(g,3),np.round(np.degrees(U0),2),np.round((X[k]-X[i])/(t[k]-t[i]),1))
