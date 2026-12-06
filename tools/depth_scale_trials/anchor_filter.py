"""Past-only scale experiments; GT is deliberately absent from this module."""
import math
import numpy as np

def apply(ts, xyz, anchors, *, mode='innovation'):
    ts=np.asarray(ts); xyz=np.asarray(xyz)
    if len(ts)<4 or xyz.shape!=(len(ts),3) or not np.all(np.diff(ts)>0):
        raise ValueError('Ordered finite trajectory required')
    if not np.isfinite(xyz).all() or mode not in ('innovation','information'):
        raise ValueError('Invalid data/filter')
    w=((ts[1:-1]-ts[:-2])/(ts[2:]-ts[:-2]))[:,None]
    ref=.5*(xyz[1:-1]+xyz[:-2]+w*(xyz[2:]-xyz[:-2]))
    events=[]
    for a in anchors:
        if a.start<ts[1] or a.end>ts[-2]:continue
        j=np.searchsorted(ts,a.end)
        events.append((max(a.available,ts[j+1]),a))
    events.sort(key=lambda x:x[0]);cursor=0;state=0.;out=xyz.copy();gains=[];audit=[]
    for k,t in enumerate(ts[:-1]):
        while cursor<len(events) and events[cursor][0]<=t+1e-10:
            ready,a=events[cursor];cursor+=1
            # Only centered references with an observed right neighbor exist.
            end=k-1
            ep=np.array([[np.interp(v,ts[1:-1][:end],ref[:end,i]) for i in range(3)] for v in (a.start,a.end)])
            own=float(np.linalg.norm(ep[1]-ep[0]));metric=a.metres
            if not np.isfinite(metric) or min(own,metric)<=0:continue
            if mode=='innovation':
                if min(own,metric)<1.:continue
                alpha=.5;relative_sigma=None
            else:
                # Explicit heuristic, NOT a calibrated covariance: endpoint
                # translation floor 5cm plus 10% systematic stereo scale floor.
                variance=(.05/metric)**2+(.05/own)**2+.1**2
                relative_sigma=math.sqrt(variance)
                if relative_sigma>.3:continue
                alpha=min(.5,.01/variance)
            innovation=alpha*(math.log(metric/own)-state)
            innovation=float(np.clip(innovation,math.log(.8),math.log(1.25)))
            state+=innovation
            audit.append(dict(available_s=ready,applied_s=float(t),start_s=a.start,end_s=a.end,own_m=own,metric_m=metric,gain=math.exp(state),relative_sigma_heuristic=relative_sigma))
        gain=math.exp(state);gains.append(gain)
        out[k+1]=out[k]+gain*(xyz[k+1]-xyz[k])
    return out,np.array(gains),audit
