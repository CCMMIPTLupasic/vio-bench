from summary import *
from correlations import truth
from diagnose import reference,net
from scipy.spatial.transform import Rotation as R
from joint import estimate_bias
def run():
    report=[]
    for n,start in [('city',310.8),('sand',66.),('sand',116.4),('ponds',112.8)]:
        o,g=truth(n)
        t=o['t'];s=np.argmin(abs(t-start));sl=slice(s,s+10)
        G,_,up,valid=reference(n,t)
        K=R.from_rotvec(np.load('result/'+n+'-angles.npz')['base'][sl])
        raw=R.from_rotvec(np.load('result/'+n+'-epi.npz')['gyro'][sl])
        poses=R.from_quat(np.load('inputs/'+n+'-ref.npz')['native'][s:s+11,4:])
        graph=poses[:-1].inv()*poses[1:]
        gt=G[s:s+11];true=np.rad2deg((gt[-1]*gt[0].inv()).as_rotvec()@up)
        assert valid[s:s+11].all()
        def delta(q):return net(q,gt,up)
        r=dict(route=n,start=t[s],end=t[s+10],turn=true,klt=delta(K),gyro=delta(raw),graph=delta(graph))
        for mode,nu in [('short',5.),('gaussian',np.inf)]:
            x=estimate_bias(o,np.load('result/'+n+'-sigma.npy'),1.,nu=nu)
            q=R.from_rotvec(-o['axis'][sl]*(o['dt'][sl]*x[sl,2])[:,None])*K
            r[mode]=delta(q)
        report.append(r);print(n,start,np.round(list(r.values())[3:],4))
    save('examples.csv',report)
if __name__=='__main__':run()
