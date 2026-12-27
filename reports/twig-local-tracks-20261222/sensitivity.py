"""Diagnostic only. Gyro-guided interpolation that hits each GT rotation exactly."""
from distribution import *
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
def check(n):
    a=dict(np.load('inputs/'+n+'.npz'));m=a['meta']
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    R=bridge(a,t);T=a['T'];C=Rotation.from_matrix(T[:3,:3])
    pos=np.column_stack([np.interp(t,a['gt'][:,0],col) for col in a['gt'][:,1:4].T])+R.apply(T[:3,3])
    q=a['fb']<.5;out=[]
    for mode,camera,p0 in [('slerp',rgb,p),('bridge',R*C,pos)]:
        x=(camera[j].inv()*camera[i])[ix].apply(rays(a['src']))
        m0=camera[j].inv().apply(p0[i]-p0[j])[ix]
        base=x[:,:2]/x[:,2:]*f+a['K'][:2,2]
        h=m0[:,:2]*x[:,2:]-m0[:,2:]*x[:,:2]
        normal=h[:,::-1]*[1,-1]/norm(h)[:,None]
        e1=dot(a['coords'][:,0]-base,normal)[q];e2=dot(a['lk']-base,normal)[q]
        distance=norm(a['coords'][:,0]-a['lk'])[q]
        out.append(dict(route=n,mode=mode,N=q.sum(),ct_mae=abs(e1).mean(),lk_mae=abs(e2).mean(),mid_mae=abs(.5*(e1+e2)).mean(),
                        correlation=spearmanr(e1,e2).statistic,both2=np.mean(np.minimum(abs(e1),abs(e2))>2),
                        angle_deg_med=np.median(np.degrees((camera.inv()*rgb).magnitude())),auc_avg=auc(distance,abs(e1+e2)>4)))
    return out
if __name__=='__main__':save('sensitivity',sum([check(n)for n in routes],[]))
