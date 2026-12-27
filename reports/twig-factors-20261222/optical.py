"""Optical rotations without seeding PnP from the IMU. Same KLT tracks, different fit."""
from signals import *
from rig.turn_check import _rotation
import cv2
cv2.setNumThreads(1)
def process(n):
    path=Path(f'optical/{n}.npz')
    if path.exists():return
    a=data(n);t=a['t'];obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    C=R.from_matrix(a['T'][:3,:3])
    out=[]
    cv2.setRNGSeed(0)
    for i in range(len(t)-1):
        block=obs[i//2];j=i%2;rot=[]
        for l,r in [(j,j+1),(j+1,j)]:
            v=_rotation(block[(block[:,0]==l)&(block[:,1]==r)],a['K'])
            if v is not None:rot.append(C*(v if l>r else v.inv())*C.inv())
        if len(rot)==2:
            q=rot[0]*R.from_rotvec(.5*(rot[0].inv()*rot[1]).as_rotvec())
            out.append(np.r_[q.as_rotvec(),(rot[0].inv()*rot[1]).magnitude()])
        else:out.append(np.full(4,np.nan))
    np.savez_compressed(path,pnp=np.array(out))
    print(n,len(out),np.isfinite(np.array(out)[:,0]).sum(),flush=True)
if __name__=='__main__':
    Path('optical').mkdir(exist_ok=True)
    for n in list(CAL)+ALL+SPOT:process(n)
