from supplement import *
from summary import read
def control(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    s=a['s'];d=estimate(a,g,t)[:,0]
    offset=extend(s,d)-s
    inv=estimate(a,np.load('stats/'+n+'-inverse.npy'),t)[:,0]
    minreg=np.where(inv*d>0,np.sign(d)*np.minimum(abs(d),abs(inv)),0.)
    tests={'two_way':extend(s,minreg),'plus1':extend(s,np.full_like(s,.01)),
           'plus2':extend(s,np.full_like(s,.02)),'plus5':extend(s,np.full_like(s,.05)),
           'average':s+offset.mean(),'lag':extend(s,np.r_[0.,d[:-1]]),
           'reverse_sign':extend(s,-d),'strict_only':s}
    tests.update({'roll'+str(k):extend(s,np.roll(d,round(k*len(s)/11))) for k in range(1,11)})
    nom=np.ones((len(s),4))
    rows=[]
    for name,target in tests.items():
        p=run(a,t,np.clip(target,-.2,.2),nom)
        row=metrics(n,name,ref,p)
        rows.append(row)
        if name=='strict_only':validate(p,ref['live'])
    print(n,np.round([r['pct'] for r in rows],2),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(control,ROUTES),[])
    save('controls.csv',out)
