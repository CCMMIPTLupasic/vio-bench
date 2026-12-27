from features import build
from split import *
SEEDS=(421,422,423,424,425,426,427,428)
def evaluate(a,ref,n,name,edges,w):
    p=publish(a,solve(a,edges,w))
    s=score(ref,p);cnt,v=independent(ref,p)
    assert s['paired']==cnt and abs(s['ape']-v)<1.e-6
    base=score(ref,ref['live'])['ape']
    return dict(route=n,model=name,**s,pct=100*(v/base-1))
def task(n):
    a=dict(np.load('data/'+n+'.npz'));ref=dict(np.load('data/'+n+'-eval.npz'))
    rows=[]
    for seed in SEEDS:
        if seed==421:
            f=np.load('features/'+n+'.npz');edges,z=f['edges'],f['z']
        else:
            edges,z=build(n,seed)
            np.savez_compressed('features/'+n+str(seed)+'.npz',edges=edges,z=z)
        w=get_weights(edges,z)
        for tag,V in [('both',w),('visual',np.column_stack([w[:,:2],np.ones_like(w[:,2:])]))]:
            rows.append(evaluate(a,ref,n,tag+str(seed),edges,V))
        print(n,seed,'split / visual',*[round(r['pct'],3) for r in rows[-2:]],flush=True)
    save('paths/seeds-'+n+'.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(task,ROUTES),[])
    save('seeds.csv',out)
