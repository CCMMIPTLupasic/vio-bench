from gain import *
from colored import infer
from memory import temporal
def one(n):
    rows=[]
    for f in [0,.25,.5,.75]:
        o,raw,c=data(n,f);cfg=json.load(open('memory.json'))
        p=infer(o,c,**cfg)
        np.testing.assert_allclose(infer(o,c,0.,1.),estimate(o,c),rtol=0.,atol=1.e-9)
        v=temporal(o,c,**cfg)
        np.testing.assert_allclose(p[:,9],v[:,4],atol=1.e-8)
        m=np.isfinite(p[:,3]);np.testing.assert_allclose(p[m,3],v[m,1],atol=1.e-9)
        r=solve_part(n,f,[('ar_joint',YawTurn(p[:,0],raw))],seeds=range(421,429)if not f else [421])
        print(n,f,np.mean([s['ape'] for s in r]),flush=True)
        rows+=r
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('ar_full.csv',sum(pool.map(one,['sand','ponds','city','m3ed','summer','winter','rosario']),[]))
