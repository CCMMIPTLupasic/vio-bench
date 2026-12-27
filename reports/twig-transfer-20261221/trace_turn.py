from probe import RobustTurn
from trajectory import *
from prior import value
from compare_diag import both
from diagnose import reference,net
from reference import score,independent
from geometry import packet_features,FB
from sensitivity import bank
from summary import read
from pathlib import Path
modes=dict(base=('base','normal'),weight=('softpoint','normal'),prior=('base','prior'),
        klt=('softpoint','klt'),nogate=('softpoint','nogate'),solo=('softpoint','solo'),
        ideal=('gt','normal'),perfect=('gt','direct'),direct=('softpoint','direct'))
def dataset(n):
    v=both(n)
    ref=dict(np.load('inputs/'+n+'-ref.npz'))
    if n in ROUTES[:4]:
        G,_,up,valid=reference(n,ref['pre'][:,0])
        v['gt']=v['base'].copy()
        ids=np.where(valid[1:]&valid[:-1]&v['ok_base'])[0]
        v['gt'][ids]=(G[ids].inv()*G[ids+1]).as_rotvec()
    return v,ref
def collect(n):
    v,ref=dataset(n)
    out={}
    for tag,(key,mode) in modes.items():
        if key not in v: continue
        turn=RobustTurn(rate_correction=value(),mode=mode)
        us,trace=poses(ref,v[key],turn)
        if tag in ('base','weight'):
            from robust_turn import RobustTurn as Original
            a,b=poses(ref,v[key],Original(rate_correction=value()))
            np.testing.assert_array_equal(trace,b)
            np.testing.assert_array_equal(us,a)
        out[tag+'_us']=us;out[tag+'_tilt']=np.array(turn.poses)
        for k in turn.log[0]:out[tag+'_'+k]=np.array([r[k] for r in turn.log])
    np.savez_compressed('cache/'+n+'.npz',**out)
    print(n,flush=True)
if __name__=='__main__':
    Path('cache').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(collect,ROUTES))
