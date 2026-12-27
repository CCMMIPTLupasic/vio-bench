from build import *
from landmark import Tracker
def check():
    K=np.array([[528.,0,319.5],[0,528.,199.5],[0,0,1]])
    rays=Builder(K,(400,640),1).ray.astype(float)
    B=Builder(K,(400,640))
    def room(T):
        v=np.einsum('ijk,lk->ijl',rays,T[:3,:3]);p=T[:3,3]
        with np.errstate(divide='ignore'):
            z=np.min((np.where(v>0,[3,1.6,9],[-3,-2,-3])-p)/v,axis=2)
        return B.build(z)
    T=delta([.008,np.deg2rad(1.5),-.012,.08,-.03,.4])
    a=room(np.eye(4));b=room(T)
    for noise in [-1,0,1]:
        init=T@delta([.003,np.deg2rad(noise),.001,.03,-.01,.02])
        E=register(b,[(a,np.eye(4))],init,K)[0]
        err=inverse(E)@T
        rot=np.rad2deg(Rotation.from_matrix(err[:3,:3]).magnitude());tr=np.linalg.norm(err[:3,3])
        print(noise,rot,tr);assert rot<.1 and tr<.02
    flat=B.build(np.full((400,640),6.))
    assert register(flat,[(flat,np.eye(4))],np.eye(4),K) is None
    r=np.random.default_rng(42)
    X=r.uniform([-1,-1,4],[1,1,7],(100,3))
    def obs(Q):
        p=np.einsum('ij,kj->ik',X-Q[:3,3],Q[:3,:3].T)
        return p[:,:2]/p[:,2:]*K.diagonal()[:2]+K[:2,2]
    d=r.integers(0,256,(100,32),dtype=np.uint8)
    q,*_=Tracker(K).estimate((obs(np.eye(4)),d,X),(obs(T),d,None))
    np.testing.assert_allclose(Rotation.from_quat(q).as_matrix(),T[:3,:3],atol=1.e-6)
    print("Flat surface and ORB-PnP checked")
if __name__=='__main__':check()
