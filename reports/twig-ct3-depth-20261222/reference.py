"""Reproject M3ED Prophesee depth into the recorded TWIG left camera, motion compensated."""
import h5py,cv2,numpy as np
from scipy.spatial.transform import Rotation,Slerp
from pathlib import Path
from functools import lru_cache
FB=63.455814478881045
def main():
    cv2.setNumThreads(1)
    c=np.load('inputs/calibration.npz');o=np.load('inputs/m3ed-obs.npz')
    gt=np.load('inputs/m3ed-klt.npz')['gt']
    fx,fy,cx,cy=c['intr']
    kp=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    K=o['K'];T=np.linalg.inv(c['T']@o['T'])
    with h5py.File('depth_complete.h5','r')as f:
        ts=f['ts'][:]*1e-6; W=np.linalg.inv(f['Cn_T_C0'][:])
        print(len(ts),len(gt),ts[[0,-1]],f['depth/prophesee/left'].shape)
        body=W@c['T']
        np.testing.assert_allclose(ts,gt[:,0],atol=1e-6,rtol=0.)
        np.testing.assert_allclose(body[:,:3,3],gt[:,1:4],atol=2e-6,rtol=0.)
        np.testing.assert_allclose(body[:,:3,:3],Rotation.from_quat(gt[:,4:]).as_matrix(),atol=2e-6,rtol=0.)
        rg=Slerp(ts,Rotation.from_matrix(W[:,:3,:3]))
        @lru_cache(maxsize=7)
        def cloud(j):
            z=f['depth/prophesee/left'][j]
            v,u=np.nonzero(np.isfinite(z)&(z>.3)&(z<150))
            ray=cv2.undistortPoints(np.c_[u,v].astype(float)[:,None]+.5,kp,c['dist'])[:,0]
            return np.c_[ray,np.ones(len(ray))]*z[v,u,None]
        def depth(j,A):
            J=T@np.linalg.inv(A)@W[j]
            X=np.einsum('ij,kj->ki',J[:3,:3],cloud(j))+J[:3,3]
            X=X[X[:,2]>.3]
            x,y=np.rint(X[:,:2]/X[:,2:]*np.diag(K)[:2]+K[:2,2]).astype(int).T
            valid=(x>=0)&(x<640)&(y>=0)&(y<400)
            D=np.zeros((400,640))
            np.maximum.at(D,(y[valid],x[valid]),FB/X[valid,2])
            return D
        for key in ['pathA','pathB']:
            a=np.load('inputs/'+key+'.npz');m=a['meta']
            src=m['source'].astype(int)
            np.testing.assert_allclose(c['ts'][src]*1e-6,m['source_s'],atol=1e-8)
            xy=a['src'].astype(int);np.testing.assert_array_equal(xy,a['src'])
            patches=np.zeros((len(m),3,9),np.float32)
            lag=np.zeros(len(m))
            for s in np.unique(src):
                t=c['ts'][s]*1e-6; j=np.argmin(abs(ts-t))
                A=np.eye(4);A[:3,:3]=rg(t).as_matrix();A[:3,3]=[np.interp(t,ts,q)for q in W[:,:3,3].T]
                sel=src==s;lag[sel]=ts[j]-t
                u,v=xy[sel].T
                for l,g in enumerate((j,j-1,j+1)):
                    D=np.pad(depth(g,A),1)
                    patches[sel,l]=np.stack([D[v+dy,u+dx] for dy in range(3) for dx in range(3)],axis=1)
            print(key,'max dt',abs(lag).max(),'center',np.sum(patches[:,0,4]>0))
            np.savez_compressed('inputs/'+key+'-depth',patches=patches,dt=lag)
if __name__=='__main__':main()
