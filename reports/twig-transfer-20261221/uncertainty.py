"""Descriptive block bootstrap. Resampling within a route, not a population test."""
from summary import *
def compare(rows,n,mode):
    y=np.array([[float(r[k])for k in ('idx','base','softpoint')]for r in rows])
    blocks=np.unique(y[:,0]//42)
    a=np.array([[len(q),*(q[:,1:]**2).sum(axis=0)] for b in blocks for q in [y[y[:,0]//42==b]]])
    rng=np.random.default_rng(20261221)
    reps=a[rng.integers(len(a),size=(5000,len(a)))].sum(1)
    res=np.sqrt(reps[:,2]/reps[:,1])-1
    v=a.sum(0)
    return dict(route=n,control=mode,n=len(y),blocks=len(blocks),original=(v[1]/v[0])**.5,weighted=(v[2]/v[0])**.5,delta=100*((v[2]/v[1])**.5-1),lo=100*np.percentile(res,2.5),hi=100*np.percentile(res,97.5))
if __name__=='__main__':
    out=[]
    for n in ROUTES[:4]:
        x=[v for v in read('all_steps')if v['route']==n]
        out.append(compare(x,n,'all'))
        if n=='city':
            out.append(compare([r for r in x if not 790<=int(r['idx'])<800],n,'drop_10'))
            out.append(compare([r for r in x if not 305<=float(r['time'])<=317],n,'drop_12s'))
    save('block.csv',out)
