"""Sensitivity to correcting metric scatter for the distance traveled, tested after the initial results."""
from robustness import *
def process(n):
    a=dict(np.load('data/'+n+'.npz'));ref=dict(np.load('data/'+n+'-eval.npz'))
    L=np.linalg.norm(np.diff(a['poses'][::2,1:4],axis=0),axis=1)
    out=[]
    for seed in SEEDS:
        f=np.load('features/'+n+('' if seed==421 else str(seed))+'.npz')
        z=f['z'].copy()
        z[:,:,1]/=np.hypot(L,.05)[:,None]
        w=get_weights(f['edges'],z)
        out.append(evaluate(a,ref,n,'fraction'+str(seed),f['edges'],w))
    print(n, np.round([r['pct'] for r in out],2),flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(process,ROUTES),[])
    save('fraction.csv',out)
