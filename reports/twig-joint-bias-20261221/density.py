"""Cross-route log scores of marginal distributions. Positive differences favor the named model.
Only offline characterization, never used to tune a replay.
"""
from correlations import *
from scipy.stats import norm,laplace,t as student
from summary import read
def density():
    groups={}
    vision=read('vision')
    for n in ROUTES[:4]:
        o,gt=truth(n)
        v=[x for x in vision if x['route']==n]
        groups[n]=dict(gyro=-np.rad2deg(gt),graph=np.rad2deg(o['graph']-gt),
            klt=np.array([float(x['klt']) for x in v]),paired=np.rad2deg(o['graph']-gt).reshape(-1,2).mean(axis=1),
            standard=np.array([float(x['klt'])/float(x['std']) for x in v]))
        for k,r in groups[n].items():groups[n][k]=r[np.isfinite(r)]
    rows=[]
    for n in groups:
        for k,y in groups[n].items():
            train=np.concatenate([g[k] for key,g in groups.items() if key!=n])
            r=dict(route=n,model=k,n=len(y))
            for tag,dist in [('gauss',norm),('laplace',laplace),('student',student)]:
                pars=dist.fit(train)
                loss=-dist.logpdf(y,*pars)
                if k=='standard':
                    sig=np.array([float(x['std']) for x in vision if x['route']==n])
                    loss+=np.log(sig)
                r[tag]=loss.mean()
                if tag=='student':r['df']=pars[0]
                r[tag+'_mean']=pars[-2];r[tag+'_scale']=pars[-1]
            rows.append(r)
            print(n,k,np.round([r[l] for l in ['gauss','laplace','student','df']],3))
    save('density.csv',rows)
if __name__=='__main__':density()
