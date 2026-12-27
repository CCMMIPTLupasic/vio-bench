"""Cross-check raw rectified SGBM disparity against temporal triangulation. Diagnostic only."""
from labels import d,groups,write,fresh
from rays import rotations,ray_error
from scipy.spatial.transform import Rotation,Slerp
import numpy as np
import sys

def inverse(x,y,K,R,t):
    # y ~ R x + rho t in calibrated pinhole coordinates
    f=K[0,0]
    def rays(x):return np.c_[(x-K[:2,2])/f,np.ones(len(x))]
    X=np.einsum('ij,kj->ki',R,rays(x))
    Y=rays(y)
    a=X[:,:2]-Y[:,:2]*X[:,2:3]
    b=Y[:,:2]*t[2]-t[:2]
    inv=(a*b).sum(1)/np.maximum(1.e-10,(b*b).sum(1))
    offset=np.linalg.norm(a-b*inv[:,None],axis=1)*f
    parallax=np.linalg.norm(a,axis=1)*f
    return inv,offset,parallax

def fit_intercept(x,y):
    # Magnitude of temporal baseline is unknown. Use a robust line vs measured disparity.
    A=np.c_[y,np.ones(len(y))]
    weight=np.ones(len(x))
    for _ in range(8):
        slope,const=np.linalg.lstsq(A*weight[:,None],x*weight,rcond=None)[0]
        res=slope*y+const-x
        weight=1/np.sqrt(1+(res/np.maximum(np.median(abs(res))*1.5,1.e-5))**2)
    return const/slope if slope>1.e-7 else np.nan

def compare(name):
    if name=='m3ed':
        a,_,clock=fresh()
        gt=np.load(d/'ref.npz')['gt']
        imu=np.load(d/'m3ed-imu.npz')
    else:
        z=np.load(d/(name+'-fresh.npz'))
        a=z['rows'].astype(float);clock=z['clock']
        imu=np.load(d/(name+'.npz'));gt=imu['gt']
    disp=np.load(d/(name+'-disparity.npy'))
    assert len(disp)==len(a)
    K,T=imu['K'],imu['T']
    G,gaps=rotations(clock,K,T,imu['stamps'],imu['rates'])
    pos=np.column_stack([np.interp(clock,gt[:,0],gt[:,j]) for j in [1,2,3]])
    Q=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(clock.clip(gt[0,0],gt[-1,0]))
    center=pos+Q.apply(T[:3,3])
    cam=Q.as_matrix()@T[:3,:3]
    records=[]; online=[]
    for ids in groups(a):
        s,k=a[ids[0],:2].astype(int)
        if len(ids)<12:continue
        X=a[ids,3:5];Y=a[ids,5:7];q=a[ids,7];raw=disp[ids]
        eligible=(q>=.85)&(raw>=2)&(raw<64)
        if gaps[k]==gaps[s]:
            R=G[k].T@G[s]
            axis=ray_error(X,Y,q,K,R)[2]
            inv,err,parallax=inverse(X,Y,K,R,axis)
            ok=eligible&(err<2)&(parallax>6)
            if ok.sum()>=12 and np.percentile(raw[ok],80)-np.percentile(raw[ok],20)>3:
                delta=fit_intercept(inv[ok]*np.sign(np.median(inv[ok])),raw[ok])
                if np.isfinite(delta):online.append([clock[k],delta])
        if clock[s]<gt[0,0] or clock[k]>gt[-1,0]:continue
        translation=cam[k].T@(center[s]-center[k])
        if np.linalg.norm(translation)<.5:continue
        inv,err,parallax=inverse(X,Y,K,cam[k].T@cam[s],translation)
        valid=eligible&(inv>0)&(err<2)&(parallax>6)
        if valid.any():records.append(np.c_[np.full(len(ids),clock[k]),raw,inv*63.45581447888104][valid])
    v=np.concatenate(records)
    online=np.array(online)
    rows=[]
    for key in ('all','2-5','5-10','10-20','20-64','gyro'):
        if key=='gyro':time,err=online.T
        else:
            if key=='all':data=v
            else:
                lo,hi=map(int,key.split('-'))
                data=v[(v[:,1]>=lo)&(v[:,1]<hi)]
            time=data[:,0];err=data[:,2]-data[:,1]
        if not len(time):continue
        row=dict(ds=name,disp=key,n=len(err),q25=np.percentile(err,25),median=np.median(err),q75=np.percentile(err,75),mae_raw=np.median(abs(err)),mae_offset=np.median(abs(err-1.5)))
        rows.append(row)
        print(name,key,len(err),*[round(row[k],3) for k in ('q25','median','q75','mae_raw','mae_offset')])
    return rows
if __name__=='__main__':write('triangulate.csv',[row for name in ['m3ed']+sys.argv[1:] for row in compare(name)])
