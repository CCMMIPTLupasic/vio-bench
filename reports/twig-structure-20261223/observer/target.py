import os,cv2,numpy as np
from pathlib import Path
cv2.setNumThreads(1)
root=Path(os.environ['FRAMES'])/'m3ed'
a=np.load('data/m3ed.npz')
imu=np.load(root/'imu.npz')
N=len(a['main_native'])
np.testing.assert_allclose(a['main_native'][:,0],imu['clock'][:N],atol=1.e-7,rtol=0.)
st=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=2)
o=a['obs']
start=np.repeat(a['keys'],np.diff(a['cuts']))
s=start+o[:,0].astype(int);t=start+o[:,1].astype(int)
target=np.zeros(len(o));ref=np.zeros(len(o))
for k in range(N):
    z=st.compute(*[cv2.imread(str(root/f'{k:05d}-{i}.png'),0) for i in [0,1]])/16.
    for index,at,out in ((s,2,ref),(t,4,target)):
        rows=np.flatnonzero(index==k)
        x,y=np.rint(o[rows,at:at+2]).astype(int).T
        ok=(x>=0)&(x<640)&(y>=0)&(y<400)
        Z=z[y[ok],x[ok]]
        out[rows[ok]]=np.where(Z>.5,Z+1.5,0.)
delta=abs(ref-o[:,6]*float(imu['fb']))
print(N,len(o),np.max(delta),np.mean(delta<1.e-4),np.mean(target>0))
np.savez_compressed('data/stereo.npz',target=target,check=delta,fb=imu['fb'])
