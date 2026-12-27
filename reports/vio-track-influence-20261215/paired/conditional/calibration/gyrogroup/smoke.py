import os,sys,types,tempfile,numpy as np,torch
from types import SimpleNamespace as NS
from pathlib import Path
sys.path.insert(0,'src/joint' if Path('src/joint').exists() else '../src/joint')
from packet_motion import measure_packet
from hook import install
from guard import decide,combine
from short_window import Pair,initial_pose,metric_points
from motion_groups import fit_groups
from scipy.spatial.transform import Rotation
def main():
    np.random.seed(420)
    n=175;fx=520
    X=np.random.uniform([50,42],[590,358],(n,2))
    K=np.array([[fx,0,320],[0,fx,200],[0,0,1.]])
    rho=np.random.uniform(.08,.3,n)
    P=np.c_[(X-[320,200])/fx,np.ones(n)]/rho[:,None]
    R=Rotation.from_rotvec([.02,-.01,.013]).as_matrix()
    Y=P@R.T+[.02,0,-.18]
    Y[:45,0]+=.4
    Y=Y[:,:2]/Y[:,2:]*fx+[320,200]
    pair=Pair(X,Y,rho,np.ones(n),None,None,1.)
    a,b,s=decide(pair,K,640,400,R,initial_pose,metric_points)
    ref=fit_groups(pair,K,640,400)
    assert a[2] and ref[2]
    np.testing.assert_allclose(a[0],ref[0],atol=1.e-6)
    assert combine(a,b,s,fx)[0][:45].mean()<.1
    assert combine(a,b,s,fx)[0][45:].mean()>.95
    m=NS(measure_packet=measure_packet)
    d=NS(sample=lambda idx,uv:(rho,np.ones(n),np.ones(n,bool)))
    cam=torch.tensor([[fx,fx,320,200.]]).repeat(2,1)
    slam=NS(jj=torch.arange(2).repeat_interleave(n),tlist=[0.,.1],kk=torch.arange(n).repeat(2),wd=640,ht=400,tracked_depth=d,
        intrinsics_=cam,targets=torch.tensor(np.r_[X,Y])[None],weights=torch.ones(1,2*n,2),joint_revision_model=NS(buffer=m))
    class Session:
        def start(self,*args):pass
    frontend=NS(install=lambda s:None)
    sys.modules['tools']=types.ModuleType('tools')
    sys.modules['tools.native_joint']=NS(sparse_frontend=frontend,online_runtime=NS(Session=Session))
    course=NS(stamps=np.arange(102)*.001,omega=np.tile([-.2,.1,-.13],(102,1)))
    with tempfile.TemporaryDirectory() as folder:
        os.environ['ONLINE_TMP']=folder
        install('singleBlend')
        session=Session();session.callback=NS(consumer=NS(T=np.eye(4),stream=NS(course=course)))
        session.start(None,None,None)
        frontend.install(slam)
        weights,split,anchors=m.measure_packet(slam,0)
        assert split and anchors==n
        assert (Path(folder)/'gyro.txt').stat().st_size>0
        assert weights[:45].mean()<.1 and weights[45:n].mean()>.95
if __name__=='__main__':main()
