"""Attribution with interpolated GT body frames on M3ED only. Offline diagnostics."""
from breakdown import *
from scipy.interpolate import interp1d
from scipy.spatial.transform import Slerp
def calculate(n,a,p,label):
    gt=a['gt']
    assert np.linalg.norm(a['lever'])<1.e-9
    p=p[(p[:,0]>=gt[0,0])&(p[:,0]<=gt[-1,0])]
    t=p[:,0]
    pos=interp1d(gt[:,0],gt[:,1:4],axis=0)(t)
    orient=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))(t)
    q=Rotation.from_quat(p[:,4:8])
    world_acc=a['acc'];ts=a['stamps']
    keep=(ts>=t[0])&(ts<=t[-1])
    up=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:]))(ts[keep]).apply(world_acc[keep]).mean(0)
    up/=np.linalg.norm(up)
    global_rot=Rotation.align_vectors(pos-pos.mean(0),p[:,1:4]-p[:,1:4].mean(0))[0]
    dx=global_rot.apply(np.diff(p[:,1:4],axis=0));dg=np.diff(pos,axis=0)
    q=global_rot*q
    mid=lambda r:r[:-1]*Rotation.from_rotvec(.5*(r[:-1].inv()*r[1:]).as_rotvec())
    Q=mid(q);G=mid(orient)
    def score(step):
        y=np.vstack((np.zeros((1,3)),step.cumsum(0)))
        return e.rms(e.align(y,pos)-pos)
    rows=[]
    for rot_tag,rot in [('estimated',Q),('reference',G)]:
        rel=rot*Q.inv()
        # Exact swing-twist decomposition about world vertical.
        quat=rel.as_quat()
        z=np.einsum('ij,j->i',quat[:,:3],up)
        yaw=Rotation.from_quat(np.c_[z[:,None]*up,quat[:,3]])
        for direction,R in [('all',rel),('yaw',yaw),('tilt',rel*yaw.inv())]:
            if rot_tag=='estimated' and direction!='all':continue
            corrected=R.apply(dx)
            rows.append(dict(route=n,tag=label,component=rot_tag+'_'+direction,ape=score(corrected),angle_rms=np.rad2deg(np.mean(R.magnitude()**2)**.5)))
    # Project displacement into the reference horizontal plane; keep estimated height or vice versa.
    diff=dg-dx;dv=np.einsum('ij,j->i',diff,up)[:,None]*up
    for component,step in [('height',dx+dv),('horizontal',dg-dv)]:
        rows.append(dict(route=n,tag=label,component=component,ape=score(step),angle_rms=''))
    return rows
if __name__=='__main__':
    rows=[]
    for n in ('sand','ponds','city','m3ed'):
        a=load(n)
        for tag,p in [('base',a['live']),('guard',np.load('paths/'+n+'-release-extended20.npz')['p'])]:
            r=calculate(n,a,p,tag);rows.extend(r)
            print(n,tag,np.round([u['ape'] for u in r],3),np.round([u['angle_rms'] for u in r[:4]],3))
    save('attitude.csv',rows)
