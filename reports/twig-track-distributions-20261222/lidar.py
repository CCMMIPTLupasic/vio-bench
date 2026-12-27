"""Reproject independent M3ED depth patches at the exact CT3 query times."""
import os,sys,cv2,h5py,numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation,Slerp
from ranges import Remote,source,ThreadPoolExecutor
datasets={'m3ed':'car_forest_tree_tunnel','sand':'car_forest_sand_1','ponds':'car_forest_into_ponds_short','long':'car_forest_into_ponds_long','spot_easy':'spot_forest_easy_1','spot_hard':'spot_forest_hard'}
cv2.setNumThreads(1)
def extract(key):
    out=Path('inputs/'+key+'-depth.npz')
    if out.exists():return
    a=np.load('inputs/'+key+'.npz');m=a['meta'];times=a['time']
    K=a['K'];base=source(datasets[key])
    local=Path(os.environ.get('PRE','.'))
    if key=='m3ed' and (local/'depth_complete.h5').exists():
        c=np.load(local/'inputs/calibration.npz');intr,dist,T,clock=(c[k]for k in ('intr','dist','T','ts'))
        dep=local/'depth_complete.h5'
    else:
        with h5py.File(Remote(base+'_data.h5'),'r')as f:
            c=f['prophesee/left/calib']
            assert c['distortion_model'][()].decode()=='radtan'
            intr,dist=c['intrinsics'][:],c['distortion_coeffs'][:]
            T=f['ovc/imu/calib/T_to_prophesee_left'][:]
            clock=f['ovc/ts'][:]
        dep=Remote(base+'_depth_gt.h5')
    assert np.isin(np.rint(times*1e6).astype(int),clock).all()
    fx,fy,cx,cy=intr
    kp=np.array([[fx,0,cx],[0,fy,cy],[0,0,1.]])
    E=np.linalg.inv(T@a['T'])
    with h5py.File(dep,'r')as f,ThreadPoolExecutor(max_workers=4)as pool:
        ts=f['ts'][:]*1e-6; W=np.linalg.inv(f['Cn_T_C0'][:])
        g=a['gt'];ix=np.abs(g[:,0,None]-ts).argmin(1)
        np.testing.assert_allclose(ts[ix],g[:,0],rtol=0,atol=1.e-6)
        body=W[ix]@T
        np.testing.assert_allclose(body[:,:3,3],g[:,1:4],atol=2e-6,rtol=0)
        np.testing.assert_allclose(body[:,:3,:3],Rotation.from_quat(g[:,4:]).as_matrix(),atol=2e-6,rtol=0)
        rg=Slerp(ts,Rotation.from_matrix(W[:,:3,:3]))
        d=f['depth/prophesee/left'];assert d.chunks==(1,720,1280)
        src=m['source'].astype(int); xy=a['src'].astype(int);np.testing.assert_array_equal(xy,a['src'])
        patches=np.zeros((len(m),9),np.float32);dt=np.zeros(len(m))
        pairs=[(s,int(np.argmin(abs(ts-times[s]))))for s in np.unique(src)]
        if isinstance(dep,Remote):
            dep.pending={}
            for _,j in pairs:
                ch=d.id.get_chunk_info_by_coord((j,0,0))
                chunk=ch.byte_offset,ch.size
                if chunk not in dep.pending:dep.pending[chunk]=pool.submit(dep.read_at,*chunk)
        for s,j in pairs:
            t=times[s];sel=src==s;dt[sel]=ts[j]-t
            z=d[j];v,u=np.nonzero(np.isfinite(z)&(z>.3)&(z<150))
            ray=cv2.undistortPoints(np.c_[u,v].astype(float)[:,None]+.5,kp,dist)[:,0]
            X=np.c_[ray,np.ones(len(ray))]*z[v,u,None]
            A=np.eye(4);A[:3,:3]=rg(t).as_matrix();A[:3,3]=[np.interp(t,ts,q)for q in W[:,:3,3].T]
            J=E@np.linalg.inv(A)@W[j]
            X=np.einsum('ij,kj->ki',J[:3,:3],X)+J[:3,3];X=X[X[:,2]>.3]
            x,y=np.rint(X[:,:2]/X[:,2:]*np.diag(K)[:2]+K[:2,2]).astype(int).T
            valid=(x>=0)&(x<640)&(y>=0)&(y<400)
            D=np.zeros((400,640));np.maximum.at(D,(y[valid],x[valid]),1/X[valid,2])
            u,v=xy[sel].T
            patches[sel]=np.stack([D[v+dy,u+dx] for dy in (-1,0,1) for dx in (-1,0,1)],axis=1)
        np.savez_compressed(out,patches=patches,dt=dt,T=T,intr=intr,dist=dist)
        print(key,len(m),np.sum((patches>0).sum(1)>=5),np.max(abs(dt)),getattr(dep,'bytes',0),flush=True)
if __name__=='__main__':
    for key in sys.argv[1:] or datasets:
        print('reading',key,flush=True)
        try:extract(key)
        except Exception as e:print('FAILED',key,str(e)[:310],flush=True)
