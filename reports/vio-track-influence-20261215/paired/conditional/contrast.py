"""Secondary test: compare conditional steps at same state, eliminate shared extra iteration."""
import numpy as np
from analyze import CASES,here,measure,write_csv

def compare(base,other,control,mode):
    result=base.copy()
    d=np.diff(other[:,1:4]-control[:,1:4],axis=0)
    orig=np.diff(base[:,1:4],axis=0)
    if mode=='longitudinal':
        norm=np.linalg.norm(orig,axis=1)
        u=orig/np.maximum(norm[:,None],1e-12)
        d=u*np.sum(u*d,axis=1,keepdims=True)
    elif mode=='transverse':
        norm=np.linalg.norm(orig,axis=1)
        u=orig/np.maximum(norm[:,None],1e-12)
        d=d-u*np.sum(u*d,axis=1,keepdims=True)
    elif mode!='all':raise ValueError(mode)
    result[1:,1:4]+=np.cumsum(d,axis=0)
    return result

def main():
    raw=np.load(here/'poses.npz')
    out=[]
    for ds in CASES:
        if ds+'_base' not in raw:continue
        with np.load(here.parents[2]/'vio-window-study-20261212'/(ds+'.npz')) as file:gt,lever=file['gt'],file['lever']
        base=raw[ds+'_base']
        print(ds)
        for contrast in ['all','longitudinal','transverse']:
            for solver in ['fixed','schur']:
                for key in ['pixel','pooled']:
                    scores=[]
                    for lag in (0,2,4,6):
                        suffix='-'+solver+('-delay'+str(lag) if lag else '')
                        candidate=compare(base,raw[ds+'_'+key+suffix],raw[ds+'_unit'+suffix],contrast)
                        vals=measure(candidate,gt,lever)
                        scores.append([vals['ape_m'],vals['mean_2s']])
                        out.append(dict(ds=ds,projection=contrast,solver=solver,kind=key,lag=lag,**vals))
                    print(contrast,solver,key,np.round(scores,4).tolist())
    write_csv(here/'contrasts.csv',out)
if __name__=='__main__':main()
