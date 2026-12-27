import sys
sys.path.extend(['../../night','../src/joint'])
import csv
from labels import fresh
import numpy as np
from short_window import Pair,initial_pose,metric_points
from guard import decide
from rays import rotations
import cv2
cv2.setNumThreads(1)
def evaluate(ds):
    a,k,t=fresh(ds)
    a=a[(a[:,1]-a[:,0]==1)&(a[:,14]>0)]
    with np.load('../../night/'+ds+'-imu.npz') as z:
        G,invalid=rotations(t,None,z['T'],z['stamps'],z['rates'])
    K=np.array([[k[0],0,k[2]],[0,k[1],k[3]],[0.,0.,1.]])
    results=[]
    for q in np.split(a,np.flatnonzero(np.diff(a[:,1]))+1):
        m=np.unique(q[:,14],return_counts=True)
        if max(m[1])>=5:q=q[q[:,14]!=m[0][np.argmax(m[1])]]
        if len(q)<12:continue
        i,j=q[0,:2].astype(int)
        if invalid[i]!=invalid[j]:continue
        pair=Pair(q[:,3:5],q[:,5:7],q[:,14],np.ones(len(q)),None,None,1.)
        s=decide(pair,K,640,480 if ds in ('park','garden') else 400,G[j].T@G[i],initial_pose,metric_points)
        if s is None:continue
        x,y,stats=s
        results.append([i,t[i]-t[0],len(q),*stats])
    p=np.asarray(results)
    print(ds,len(p),'visual split',int(p[:,5].sum()),'gyro split',int(p[:,6].sum()),'changed',int(p[:,7].sum()),'changed & split',int((p[:,7]*p[:,6]).sum()),'median_px',np.median(p[:,3]),flush=True)
    np.savetxt(ds+'-probe.csv',p,delimiter=',',header='idx,second,n,rot_px,gain,visual_split,gyro_split,change,gain_single,membership_difference')
if __name__=='__main__':
    for n in sys.argv[1:]:evaluate(n)
