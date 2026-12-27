"""Diagnostic replacement of measured rotations in the extra heading module only."""
from full_est import *
from prior import value
from robust_turn import RobustTurn
from diagnose import reference
class Probe(RobustTurn):
    def __init__(self,ref,tag,inc):
        super().__init__(rate_correction=value())
        t=ref['pre'][:,0];g=ref['gt']
        from scipy.spatial.transform import Slerp
        truth=Slerp(g[:,0],R.from_quat(g[:,4:8]))(np.clip(t,g[0,0],g[-1,0]))
        ok=(t>=g[0,0])&(t<=g[-1,0]);use=ok[:-1]&ok[1:]
        gt=(truth[:-1].inv()*truth[1:]).as_rotvec()
        self.graph=None;self.j=0
        if tag in ('gt_graph','gt_both'):
            rot=R.from_quat(ref['native'][:len(t),4:])
            x=(rot[:-1].inv()*rot[1:]).as_rotvec()
            x[use]=gt[use]
            chain=[rot[0]]
            for d in R.from_rotvec(x):chain.append(chain[-1]*d)
            self.graph=R.concatenate(chain).as_quat()
        if tag in ('gt_klt','gt_both'):
            valid=use&np.isfinite(inc[:,0])
            inc[valid]=gt[valid]
    def push(self,pose):
        if self.graph is not None:
            pose=pose.copy();pose[4:]=self.graph[self.j];self.j+=1
        super().push(pose)
def one(n):
    a=dict(np.load('inputs/'+n+'-ref.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    tags=['continuous','gt_klt','gt_graph','gt_both']
    values={tag:inc.copy() for tag in tags}
    configs=[(tag,Probe(a,tag,values[tag])) for tag in tags]
    rows=solve_part(n,0,configs,variants=values,seeds=range(421,429))
    print(n,[np.round(np.mean([v['ape'] for v in rows if v['model']==tag]),5) for tag in tags],flush=True)
    for r in rows:
        if r['model']=='continuous':
            base=next(float(b['ape'])for b in read('additional') if b['model']=='continuous' and b['route']==n and b['start']=='0' and int(b['seed'])==r['seed'])
            np.testing.assert_allclose(r['ape'],base,atol=1.e-7,rtol=0.)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('oracle.csv',sum(pool.map(one,ROUTES[:4]),[]))
