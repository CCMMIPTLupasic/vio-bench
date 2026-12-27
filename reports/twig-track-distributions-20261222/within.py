"""Concordance for bad vs good tracks evaluated in the very same image pair."""
import numpy as np
from distribution import save,auc,routes

def within(z):
    rows=[]
    for n in routes:
        mask=(z['route']==n)&(z['fb']<.5)
        ids=z['s'][mask]*1000+z['t'][mask]
        order=np.argsort(ids)
        chunks=np.split(order,np.flatnonzero(np.diff(ids[order]))+1)
        d=z['d'][mask]
        for k in ('co','lk','avg'):
            out=abs(z[k][mask])>2
            weights=[];scores=[]
            for ind in chunks:
                m=out[ind];w=int(m.sum())*int((~m).sum())
                if w:
                    weights.append(w);scores.append(auc(d[ind],m))
            rows.append(dict(route=n,field=k,N=len(d),pairs=len(chunks),mixed=len(scores),
                             comparisons=sum(weights),pooled=auc(d,out),within=np.average(scores,weights=weights),
                             equal=np.mean(scores)))
    return rows
if __name__=='__main__':save('within',within(dict(np.load('pairs.npz'))))
