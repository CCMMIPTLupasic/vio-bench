from conditional import *
from scipy.special import expit
def training(n,mode):
    a,m,*_=setup(n)
    ok,u,c,v=features(a)
    y,r=truth(n,a,mode)
    ref_u=truth(n,a,mode,axis=True)
    sel=ok&m&np.isfinite(y)
    gap=dot(a['target']-a['depth'][:,:2],u)
    proj=gap*dot(ref_u,u)
    return y[sel],gap[sel],proj[sel],np.log1p(abs(c[sel]))
def coeff(data,n,k):
    src=[j for j in data if j!=n]
    def loss(b):
        costs=[]
        for j in src:
            y,g,p,z=data[j]
            err=y-expit(b[0]+(b[1]*z if k==2 else 0))*p
            costs.append(np.mean(np.log1p(err**2)))
        return np.mean(costs)
    res=minimize(loss,-np.ones(k),method='L-BFGS-B',bounds=[(-10.,10.)]*k)
    assert res.success
    return res.x.tolist()
def study():
    rows=[];models={}
    for mode in ('slerp','bridge'):
        data={j:training(j,mode) for j in names}
        for n,(y,g,p,z) in data.items():
            b=coeff(data,n,1);d=coeff(data,n,2)
            if mode=='slerp':models[n]=[b,d]
            for key,alpha in [('base',0),('replace',1),('partial',expit(b[0])),('conditional',expit(d[0]+d[1]*z))]:
                e=abs(y-alpha*p)
                rows.append(dict(mode=mode,route=n,method=key,sign=(g*y>0).mean(),corr=spearmanr(g,y).statistic,
                    mean_fraction=np.mean(alpha),intercept=d[0],slope=d[1],median=np.median(e),mae=e.mean(),tail=(e>2).mean(),cost=np.mean(np.log1p(e**2))))
            print(mode,n,np.round([expit(b[0]),d[0],d[1],*[r['median'] for r in rows[-4:]]],3))
    save('signed',rows)
    Path('signed.json').write_text(json.dumps(models,indent=2))
if __name__=='__main__':study()
