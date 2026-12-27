import numpy as np
from tools.native_joint.track_information import augment
from tools.native_joint.joint_packet import PacketNoise
from scipy.spatial.transform import Rotation

def test_disparity_jacobian():
    count=20;rng=np.random.default_rng(26)
    K=np.diag([510.,510.,1.]);T=np.eye(4);T[:3,3]=[.03,-.05,-.2]
    pos=rng.normal(0,.15,(3,3))
    R=Rotation.from_rotvec(rng.normal(0,.05,(3,3)))
    p=np.c_[np.arange(3)*.12,pos,R.as_quat()]
    rows=np.zeros((count,12));rows[:,:2]=np.tile([[0,1],[1,0],[1,2],[2,1]],(5,1))
    rows[:,2:6]=rng.normal(0,100,(count,4))
    rows[:,6]=rng.uniform(.1,.3,count);rows[:,7]=rng.uniform(4,16,count);rows[:,11]=62
    r,H=augment(p,rows,K,T,1.,np.zeros(3),PacketNoise(),np.zeros((count,2)),np.zeros((count,2,10)),'target_only')
    def error(dx):
        w=np.vstack([np.zeros(3),dx[:6].reshape(2,3)])
        d=Rotation.from_rotvec(w)*R
        steps=Rotation.from_rotvec(.5*(w[1:]+w[:-1])).apply(np.diff(pos,axis=0))*(1+dx[9])
        centers=np.vstack([np.zeros(3),np.cumsum(steps,axis=0)])+d.apply(T[:3,3])
        i,j=rows[:,:2].astype(int).T
        x=np.c_[rows[:,2:4]/510.,np.ones(count)]
        z=d[j].inv().apply(d[i].apply(x)+(centers[i]-centers[j])*rows[:,6:7])[:,2]
        return (z*rows[:,7]-rows[:,6]*62)*.7/.5
    np.testing.assert_allclose(error(np.zeros(10)),r[:,2],atol=1.e-8)
    for k,h in enumerate(np.eye(10)*1.e-6):
        np.testing.assert_allclose((error(h)-error(-h))/2.e-6,H[:,2,k],atol=1.e-7)
def test_paired_results():
    import csv
    for name in ['transfer','klt']:
        with open(name+'.csv')as f:rows=list(csv.DictReader(f))
        for n in set(r['route']for r in rows):
            sub=[r for r in rows if r['route']==n]
            assert len(set((r['poses'],r['paired']) for r in sub))==1
            assert np.isfinite([float(r['ape'])for r in sub]).all()
