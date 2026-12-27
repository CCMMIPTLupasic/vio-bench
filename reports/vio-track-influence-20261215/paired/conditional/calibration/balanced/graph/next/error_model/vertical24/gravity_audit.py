"""Physical consistency control using M3ED reference poses, evaluation only."""
from kinematic import *
from scipy.spatial.transform import Slerp
from scipy.interpolate import CubicSpline
def evidence(a):
    gt=a['gt'];s=a['stamps']
    gt=gt[(gt[:,0]>=s[0])&(gt[:,0]<s[-1])]
    t=gt[:,0];q=R.from_quat(gt[:,4:])
    # Directly use the GT timestamps for quadrature to avoid interpolation of
    # camera-centred GT chords. Exact piecewise-constant world force integration.
    F,J=integral(a,gt)
    rows=[];trace=[]
    for span in (2.,5.,10.):
        for smooth in (.5,1.5):
            right=np.arange(len(t));left=np.minimum(t.searchsorted(t-smooth),np.maximum(0,right-1))
            old=t.searchsorted(t-span)
            dt=np.maximum(1.e-7,t-t[left])
            velocity=(gt[:,1:4]-gt[left,1:4])/dt[:,None]
            tau=.5*((t-t[old])+(t[left]-t[left[old]]))
            ok=(tau>=span-.2)&(left[old]>0)
            for tag,v in [('corrected',velocity),('raw',np.zeros_like(velocity))]:
                z=(J-J[left])/dt[:,None]-v
                u=(z-z[old])/np.maximum(1.e-7,tau[:,None])
                g=unit(u[ok]);time=t[ok];m=norm(u[ok])
                b=unit(g[time<time[0]+5.].mean(0));e=unit(g[time>time[-1]-5.].mean(0))
                angle=np.degrees(np.arccos(np.clip(dot(g,b),-1.,1.)))
                change=np.degrees(np.arccos(np.clip(b@e,-1.,1.)))
                rows.append(dict(span=span,smooth=smooth,mode=tag,first=time[0],last=time[-1],
                    degrees=change,median=np.median(m),p05=np.percentile(m,5),p95=np.percentile(m,95)))
                if smooth==.5 and span==5.:
                    for ti,ang,mag in zip(time,angle,m):
                        trace.append(dict(mode=tag,time=ti,angle=ang,mag=mag))
    write('reference_vertical.csv',rows);write('reference_trace.csv',trace)
    return rows
if __name__=='__main__':
    for r in evidence(load('m3ed')):
        print(r['span'],r['smooth'],r['mode'],round(r['degrees'],3),round(r['median'],3))
