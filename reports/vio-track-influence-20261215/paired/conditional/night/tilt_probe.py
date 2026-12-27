from labels import *
from vertical import forward_rotation,corrected_vertical,replace
with zipfile.ZipFile('pilot2.zip') as z:p=np.loadtxt(io.BytesIO(z.read('n1/m3ed-capture/live.txt')))[:-1,:8]
a=np.load('ref.npz');gt=a['gt'];imu=np.load('m3ed-imu.npz')
t=p[:,0];G=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(t);R=Rotation.from_quat(p[:,4:8])
C=a['T'][:3,:3]
B=forward_rotation(t,imu['stamps'],imu['rates'],np.load('acc.npz')['m3ed'])
U=B[0]
ideal=(R[0]*G[0].inv()*G*R.inv()).as_rotvec()
pitch=R.apply(C[:,0])
def ang(rot):return np.degrees(np.sum(rot*pitch,1))
rot,spd,mask,mag=corrected_vertical(p,B,reference='initial')
mean=corrected_vertical(p,B,reference='mean')[0]
raw=corrected_vertical(p,B,reference='mean',vx=False)[0]
up=R[0].apply(-C[:,1])
def residual(u):
 return np.degrees((G[0]*u[0].inv()*u*G.inv()).as_rotvec())
if __name__=='__main__':
 print('t GT-corr gyroonly vert mean noV mag mps')
 for k in range(0,len(t),80):
  print(round(t[k],1),np.round([ang(v)[k] for v in [ideal,(R[0]*U*R.inv()).as_rotvec(),rot,mean,raw]]+[mag[k],spd[k]],2))
 print('gyro end',residual(U)[-1])
 print('gt and accel avg',np.mean(G.apply(np.stack([np.interp(t,imu['stamps'],v) for v in np.load('acc.npz')['m3ed'].T],axis=-1)),axis=0))
