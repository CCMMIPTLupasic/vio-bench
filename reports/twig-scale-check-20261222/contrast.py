from trials import *
from rig.gravity_window import ForceIntegral
from rig.motion_scale import MotionScale
from types import SimpleNamespace
def contrasts(n,frac):
    data=inputs(n); a,init,st,w,acc,corr=data
    p=np.load(filename(n,'base',frac,0)+'.npz')['path']
    integ=ForceIntegral(st,acc);v=[];nodes=[]
    for i,r in enumerate(p):
        integ.advance(r[0],Rotation.from_quat(r[4:]))
        if i%2:continue
        if i:
            dt=r[0]-p[i-2,0]
            nodes.append(SimpleNamespace(time=r[0]-.5*dt,force_mean=(integ.second-u)/dt,velocity=(r[1:4]-p[i-2,1:4])/dt))
            step=dict(route=n,frac=frac,k=i//2-1,t=r[0]-p[0,0])
            for sec in (1,2,3,6):
                g=[s for s in nodes if s.time>=nodes[-1].time-sec]
                if g[-1].time-g[0].time<.8*sec:shift,wt=0.,0.
                else:shift,wt=MotionScale._measure(g)
                step['shift'+str(sec)]=shift;step['wt'+str(sec)]=wt
            v.append(step)
        u=integ.second.copy()
    return v
if __name__=='__main__':
    save('imu',[r for n in ns for frac in [0,.5] for r in contrasts(n,frac)])
