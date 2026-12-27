from path_test import *
from compare_diag import both
from signals import observations
from joint import estimate_bias,JointTurn
def complete(n):
    v=both(n)
    v.update(dict(np.load('result/'+n+'-controls.npz')))
    return v
def third(n):
    v=complete(n)
    a=dict(np.load('inputs/'+n+'-ref.npz'));b=np.load('result/'+n+'-epi.npz')
    q=v['softpoint']
    o=observations(b['gyro'],a['pre'],a['native'],a['gyro'],a['stamps'],a['acc'],q,b['epi'])
    rows=[]
    for f in [0,.25,.5,.75]:
        k=2*int(f*(len(q)//2))
        sd=np.load('result/'+n+'-sigma.npy')[k:]
        x=estimate_bias({l:v0[k:] for l,v0 in o.items()},sd,1.)
        policy=JointTurn(x[:,1],x[:,0]-np.nan_to_num(o['old'][k:]),x[:,2])
        conf=[(m,RobustTurn(rate_correction=value()))for m in ['soft_shuffle','cross']]+[('joint_soft',policy)]
        inc={m:v[m if m!='joint_soft'else 'softpoint'][k:]for m,_ in conf}
        r=solve_part(n,f,conf,variants=inc,seeds=range(421,429) if not f else [421]);rows+=r
        print(n,f,np.round([np.mean([w['ape']for w in r if w['model']==m])for m,_ in conf],5),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3)as pool:save('third_runs.csv',sum(pool.map(third,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
