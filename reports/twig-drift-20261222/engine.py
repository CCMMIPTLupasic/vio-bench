"""Saved TWIG graph -> heading, posterior, local velocity solve, live poses and metrics."""
import os,sys
from pathlib import Path
import update
from build import save,read,np
from scipy.spatial.transform import Rotation as R
from concurrent.futures import ProcessPoolExecutor
BASE=Path.cwd()
OLD=update.OLD.absolute()
sys.path.insert(1,str(OLD))
from full_est import load,packet_features,bank,FB,get_weights,run,score,independent
from reference import pairs,align
from trajectory import poses
from robust_turn import RobustTurn
from prior import value
ALL=update.ROUTES+['summer','winter','rosario']
FOUR=ALL[:4]
class Replay:
    def __init__(self,n,seeds=range(421,429)):
        self.n=n
        os.chdir(OLD)
        try:
            self.a,_,self.t,_=load(n)
            self.ref=dict(np.load('inputs/'+n+'-ref.npz'))
            o=dict(np.load('inputs/'+n+'-obs.npz'))
            self.groups=np.split(o['rows'],o['cut'][:-1]);self.K,self.T=o['K'],o['T']
            self.b=poses(self.ref,np.load('result/'+n+'-angles.npz')['base'],RobustTurn(rate_correction=value()))[0]
            self.w={k:get_weights(self.t,np.load('features/'+n+(''if k==421 else str(k))+'.npz')['z'])for k in seeds}
            self.expected={int(r['seed']):float(r['ape'])for r in read('additional.csv')if r['route']==n and r['model']=='continuous' and float(r['start'])==0}
            self.raw=np.load('result/'+n+'-epi.npz')['gyro']
        finally:os.chdir(BASE)
        self.results=[];self.paths={};self.targets={}
    def fit(self,b):
        h=np.array([packet_features(b[2*l:2*l+3],self.groups[l],self.K,self.T,FB[self.n]) for l in range(len(self.t)-1)])
        return np.clip(bank(dict(self.a,poses=b),h,self.t)[0][:,-2],-.2,.2)
    def evaluate(self,tag,b=None,target=None,paths=None):
        if paths is None:
            if b is None:b=self.b
            if target is None:target=self.fit(b)
            self.targets[tag]=target
            inp=dict(self.a,poses=b)
            paths={k:run(inp,self.t,target,w)for k,w in self.w.items()}
        self.paths[tag]=paths
        for seed,path in paths.items():
            m=score(self.ref,path);cnt,v=independent(self.ref,path)
            assert cnt==m['paired']and abs(m['ape']-v)<1.e-6
            if tag=='base':np.testing.assert_allclose(v,self.expected[seed],atol=1.e-7)
            self.results.append(dict(route=self.n,model=tag,seed=seed,**m))
        print(self.n,tag,round(np.mean([r['ape']for r in self.results if r['model']==tag]),6),flush=True)
    def errors(self,p):
        g=self.ref['gt'];j,i=pairs(p[:,0],g)
        truth=g[i,1:4];x=p[j,1:4]+R.from_quat(p[j,4:]).apply(self.ref['lever'])
        return np.c_[p[j,0],truth,align(x,truth)-truth]
def rotate(x,q):
    out=x.copy()
    out[:,4:]=(q*R.from_quat(x[:,4:])).as_quat()
    out[1:,1:4]=x[0,1:4]+np.cumsum(q[:-1].apply(np.diff(x[:,1:4],axis=0)),axis=0)
    return out
def one(n):
    w=Replay(n);w.evaluate('base')
    k=next(float(r['k'])for r in read('fusion_summary.csv')if r['route']==n and r['span']=='1'and r['model']=='imu_far')
    p=update.apply(n,'imu_far',k)
    q=R.from_quat(p[:,4:])*R.from_quat(w.b[:,4:]).inv()
    np.testing.assert_allclose(rotate(w.b,q)[:,1:4],p[:,1:4],atol=1.e-8)
    w.evaluate('far',p)
    w.evaluate('fixed_scale',p,target=w.targets['base'])
    w.evaluate('scale_alone',w.b,target=w.targets['far'])
    # Replay the same correction on the output, respecting the timestamp of the last available anchor.
    idx=w.b[:,0].searchsorted(w.a['at'],side='right')-1
    assert np.all(idx>=-1)
    Q=q[np.maximum(idx,0)]
    w.evaluate('post',paths={s:rotate(v,Q) for s,v in w.paths['base'].items()})
    for r in read('ape.csv'):
        if r['route']==n and r['model']in ('base','far'):
            x=next(a for a in w.results if a['model']==r['model']and a['seed']==int(r['seed']))
            np.testing.assert_allclose(x['ape'],float(r['ape']),atol=1.e-7)
    np.savez_compressed('trace/'+n+'.npz',t=w.b[:,0],q=q.as_rotvec(),scale0=w.targets['base'],scale1=w.targets['far'],**{m:np.stack([w.errors(p)for p in v.values()])for m,v in w.paths.items()})
    save('trace/'+n+'.csv',w.results)
    return w.results
if __name__=='__main__':
    Path('trace').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:save('ablation.csv',sum(pool.map(one,['sand','m3ed','ponds','city']),[]))
