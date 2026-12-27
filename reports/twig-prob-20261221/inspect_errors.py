from prior import CAL,value
from replay import ROUTES,save
import numpy as np
from scipy.stats import spearmanr
def load_obs(n):
    return dict(np.load('obs/'+n+'.npz'))
def errors(n):
    o=load_obs(n);x=o['truth'];z=o['z'];g=value()*o['omega']-x;v=z-x
    ok=np.isfinite(v+g)
    print(n,ok.sum(), 'biasG, V, stdG,V, corr, raw68',np.round([np.nanmedian(g),np.nanmedian(v),np.nanstd(g),np.nanstd(v),np.corrcoef(g[ok],v[ok])[0,1],np.mean(abs(v[ok])<o['sigma'][ok])],4))
    print('median sigma,rev,jitter / corr to G, V',np.round([np.nanmedian(o[k])for k in ('sigma','rev','jitter')]+[spearmanr(o[k][ok],abs(e[ok])).statistic for e in [g,v] for k in ('sigma','rev','repro','jitter')],3))
if __name__=='__main__':
    for n in list(CAL)+ROUTES[:4]:errors(n)
