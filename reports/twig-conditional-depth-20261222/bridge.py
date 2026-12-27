import numpy as np
from axes import Slerp, Rotation, integrate
def bridge(a,t):
    g=a['gt']
    tk=g[g[:,0].searchsorted(t[0],side='right')-1:g[:,0].searchsorted(t[-1])+1]
    knots=tk[:,0];alltimes=np.unique(np.r_[knots,t])
    imu=integrate(alltimes,a['stamps'],a['rates'],interpolation='linear')
    rr=Rotation.from_quat(tk[:,4:])
    anchor=rr*imu[np.searchsorted(alltimes,knots)].inv()
    rot=Slerp(knots,anchor)(alltimes)*imu
    assert (rot[alltimes.searchsorted(knots)].inv()*rr).magnitude().max()<1.e-7
    return rot[alltimes.searchsorted(t)]
