"""Empirical dependencies. Never correlate adjacent, overlapping 1 s windows."""
from pathlib import Path
import numpy as np,csv
from scipy.stats import spearmanr,laplace,norm,t
def dependence():
    rows=[]
    for f in sorted(Path('series').glob('*.npz')):
        z=np.load(f)
        for k in ('short','shortbias','v10'):
            if k not in z:continue
            u=z[k][::10 if k=='v10' else 1]
            x,y=u[:,1],u[:,3];step=1 if k=='v10' else .1
            keep=x>.3 if k=='v10' else np.ones(len(x),bool)
            def corr(err):
                v=np.abs(np.diff(u[:,0])-step)<.012
                return np.corrcoef(err[1:][v],err[:-1][v])[0,1]
            r=dict(route=f.stem,kind=k,N=len(x),N_move=keep.sum(),lag_signed=corr(y),lag_abs=corr(abs(y)),rho_abs=spearmanr(abs(x[keep]),abs(y[keep])).statistic,
                rho_signed=spearmanr(x[keep],y[keep]).statistic,offset=np.median(y))
            # contiguous held blocks, location and scale from remaining blocks
            for name,law in [('normal',norm),('laplace',laplace),('student',t)]:
                scores=[]
                for test in np.array_split(np.arange(len(y)),5):
                    train=np.delete(y,test);p=law.fit(train)
                    scores.extend(-law.logpdf(y[test],*p))
                r[name]=np.mean(scores)
            rows.append(r)
            print(f.stem,k,np.round(list(r.values())[4:],3))
    with open('dependence.csv','w')as stream:
        w=csv.DictWriter(stream,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':dependence()
