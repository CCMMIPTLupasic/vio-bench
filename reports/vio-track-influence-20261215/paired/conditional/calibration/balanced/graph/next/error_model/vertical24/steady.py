"""Numerical stability, no real-world accuracy claim. Exact straight constant motion."""
import numpy as np
from tools.native_joint.velocity_window import VelocityWindow
from common import write
from scipy.spatial.transform import Rotation
def run():
    dt=.1
    stamps=np.arange(3600*100+1,dtype=float)*.01
    force=np.tile([0.,0.,9.81],(len(stamps),1))
    records=[]
    for observer in [False,True]:
        w=VelocityWindow(stamps,force,observer=observer)
        q=np.array([0.,0.,0.,1.])
        cov=np.eye(10)*1.e-6;cov[9,9]=.012**2
        maxerr=np.zeros(2); track=np.zeros(5)
        for k in range(36001):
            t=k*dt
            p=np.r_[t,1.5*t,0.,0.,q]
            y=w.advance(p,q,True,1.,cov)
            if not y:continue
            u=y[-1]
            err=[np.linalg.norm(u[1:4]-p[1:4]),Rotation.from_quat(u[4:]).magnitude()]
            maxerr=np.maximum(maxerr,err)
            state=w.gravity
            track=np.maximum(track,[len(w.nodes),len(w.recent),len(state.trend.points),
                    len(state.observer.long) if observer else 0,len(state.observer.vibration) if observer else 0])
            assert np.isfinite(u).all()
            if k%3000==0:
                row=dict(observer=observer,time=t,error=err[0],maxpos=maxerr[0],maxrot=maxerr[1],
                        nodes=track[0],revisions=track[1],trend=track[2],observer_history=track[3],imu_history=track[4])
                records.append(row);write('steady.csv',records)
                print(row,flush=True)
        assert np.all(track<=[16,4,401,66,301])
        assert maxerr[0]<.001 and maxerr[1]<1.e-6
if __name__=='__main__':run()
