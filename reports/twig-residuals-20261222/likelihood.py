from middle import *
from scipy.stats import rankdata,spearmanr
def nll(p,x,r):
    a=np.einsum('ij,j->i',x,p[:-1]);nu=np.exp(p[-1])
    return np.log(2*np.pi)+2*a+.5*(nu+2)*np.log1p(r*r*np.exp(-2*a)/nu)
def flags(a):
    # KLT L1 intensity average over the patch, and forward-back consistency.
    return np.column_stack([np.ones(len(a)),np.log1p(a['photo']),np.log1p(100*a['fb'])])
def train(d,idx):
    x=flags(d)[:,idx]
    p=minimize(lambda v:nll(v,x,d['epe']).mean(),np.r_[-3.,np.zeros(len(idx))],bounds=[(-12,5)]+[(-5,5)]*(len(idx)-1)+[(-3,6)],tol=1e-10)
    assert p.success,p
    return p.x
def auc(y,v):
    a=y.sum();b=len(y)-a
    return (rankdata(v)[y].sum()-a*(a+1)*.5)/(a*b)if a*b else np.nan
def main():
    d=np.genfromtxt('middle.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    d=d[d['accepted']==1];names=np.unique(d['scene']);out=[];forecasts=[]
    for n in list(names)+['all']:
        train_set=d[d['scene']!=n]
        test=d[d['scene']==n]if n!='all'else d
        r=test['epe'];x=flags(test)
        for tag,idx in [('fixed',[0]),('photo',[0,1]),('fb',[0,2]),('both',[0,1,2])]:
            p=train(train_set,idx);s=np.exp(np.einsum('ij,j->i',x[:,idx],p[:-1]));nu=np.exp(p[-1])
            prob=(1+1./(nu*s*s))**(-nu/2)
            p3=(1+9./(nu*s*s))**(-nu/2)
            if tag=='both' and n!='all':
                forecasts.extend([dict(scene=n,x=g['x'],y=g['y'],error=g['epe'],s=si,p1=q1,p3=q3)for g,si,q1,q3 in zip(test,s,prob,p3)])
            out.append(dict(scene=n,model=tag,count=len(r),nll=nll(p,x[:,idx],r).mean(),nu=nu,intercept=p[0],photo=p[1]if 1 in idx else 0.,fb=p[-2] if 2 in idx else 0.,
                       brier=np.mean((prob-(r>1))**2),prob1=prob.mean(),over1=(r>1).mean(),auc1=auc(r>1,prob),auc3=auc(r>3,p3)))
    save('conditional.csv',out);save('forecasts.csv',forecasts)
    for k in ('fixed','photo','fb','both'):
        v=[r for r in out if r['model']==k and r['scene']!='all']
        print(k,np.round([np.nanmean([r[t]for r in v])for t in ('nll','brier','prob1','over1','auc1','auc3')],5))
    print(out[-1])
    v=np.array([[r['error'],r['p1'],r['p3']]for r in forecasts])
    for g in np.array_split(v[v[:,1].argsort()],5):print(np.round([g[:,1].mean(),(g[:,0]>1).mean(),g[:,2].mean(),(g[:,0]>3).mean()],3))
if __name__=='__main__':main()
