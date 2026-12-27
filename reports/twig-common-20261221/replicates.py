from supplement import *
SEEDS=range(421,429)
def task(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    opts=options(a,g,t,z)
    rows=[]
    for seed in SEEDS:
        f=np.load('features/'+n+('' if seed==421 else str(seed))+'.npz')
        w=get_weights(t,f['z'])
        for name in ['bound','unshrunk','pixel']:
            s=opts[name][0]
            p=run(a,t,s,w)
            row=metrics(n,name,ref,p)
            rows.append(dict(**row,seed=seed))
            if seed==421:
                if name=='bound':validate(p,np.load('paths/'+n+'-weighted.npz')['p'])
                np.savez_compressed('paths/'+n+'-'+name+'-joint.npz',p=p,target=s)
        print(n,seed,np.round([r['pct'] for r in rows[-3:]],3),flush=True)
    save('paths/'+n+'-seeds.csv',rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(task,ROUTES),[])
    save('seeds.csv',out)
