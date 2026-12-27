"""Use measured scale at the latest settled packet to propagate the head position."""
from baseline import *
def propagate(a,raw,refined,rate,weight=1.,tau=0):
    out=emit(a,refined)
    mask=np.isfinite(a['at'])
    index=a['native'][:,0].searchsorted(a['at'][mask])
    anchor=refined[index,1:4]
    delta=out[mask,1:4]-anchor
    out[mask,1:4]=anchor+delta*(1.+weight*(rate[index,None]-1))
    return out

def estimate(native,raw,span,method):
    t=native[::2,0]
    A=native[::2,1:4];B=raw[::2,1:4]
    def norm(a):return np.linalg.norm(np.diff(a,axis=0),axis=1)
    x=norm(A);y=norm(B)
    w=1. if method=='ratio' else np.minimum(1.,.12/np.maximum(np.abs(y/np.maximum(x,1e-8)-1),1.e-6))
    i=np.maximum(0,np.searchsorted(t,t-span,side='right')-1)
    def ahead(v):
        u=np.r_[0,np.cumsum(v*w)]
        return u-u[i]
    k=(ahead(y)+.5)/(ahead(x)+.5)
    return np.repeat(k,2)[:len(native)]
def evaluate(n):
 a=data(n);z=np.load(n+'.npz');raw=z['raw']
 y=tilt(a,raw,3)
 records=[]
 for s in [1,3,7,15,60]:
    for m in ['ratio','robust']:
        rate=estimate(a['native'],raw,s,m)
        for k in [0,.5,1.]:
            p=propagate(a,raw,y,rate,k)
            records.append(dict(ds=n,span=s,method=m,weight=k,ape=metric(a,p)))
 return records
if __name__=='__main__':
 rows=[r for n in DS for r in evaluate(n)]
 with open('horizon.csv','w') as stream:
    w=csv.DictWriter(stream,rows[0].keys());w.writeheader();w.writerows(rows)
 for r in rows[:30]:
    if not r['weight'] and r!=rows[0]:continue
    print(r['span'],r['method'],r['weight'],*[round(q['ape'],4) for q in rows if (q['method'],q['span'],q['weight'])==(r['method'],r['span'],r['weight'])])
