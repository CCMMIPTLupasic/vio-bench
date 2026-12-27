"""Empirical predictive checks. GT is a training/evaluation target, never a predictor."""
from selection import *
def dataset(w,tr):
    k=np.flatnonzero(w.valid)
    g=groups_for(w,k)
    score=gyro_score(w,k,g,tr)
    _,_,_,_,_,_,rgb,p,_,_,f=geometry(w.a)
    i,j=w.s[k],w.d[k]
    x=(rgb[j].inv()*rgb[i]).apply(w.rays(w.a['src'][k]))
    v=rgb[j].inv().apply(p[i]-p[j])
    normal=np.cross(v,x)
    length=norm(normal[:,:2]/f)
    val=abs((normal*w.rays(w.xy[tr][k])).sum(1))/np.maximum(length,1.e-10)
    valid=(norm(v)>.02)&(length>1e-8)&(x[:,2]>.1)
    lookup={(i,j):p for p,(i,j) in enumerate(zip(w.a['meta']['point_id'][k],w.d[k]))}
    prev=np.array([lookup.get((i,j-1),-1) for i,j in zip(w.a['meta']['point_id'][k],w.d[k])])
    good=(prev>=0)&valid
    # Current and previous source-to-target discrepancy relative to motion from all other cells.
    v=np.digitize(score,[.5,1.,2.])
    age=w.age[k]-1
    return np.c_[age,v,v[prev],val][good]
def score(train,test,cols,cut):
    def code(a):
        u=a[:,0].astype(int).copy()
        for c in cols:u=u*4+a[:,c].astype(int)
        return u
    x=code(train);z=code(test)
    n=10*4**len(cols)
    total=np.bincount(x,minlength=n)
    hit=np.bincount(x,weights=(train[:,3]>cut),minlength=n)
    p=(hit[z]+1)/(total[z]+2)
    y=(test[:,3]>cut)
    return dict(brier=np.mean((p-y)**2),nll=-np.mean(np.log(np.where(y,p,1-p))),N=len(z),rate=y.mean())
if __name__=='__main__':
    rows=[]
    for group,names in [('car',routes[:4]),('spot',routes[4:])]:
        for tr in ('ct3','klt'):
            data={}
            for n in names:
                w=Window(n);w.support(True);data[n]=dataset(w,tr)
            for n in names:
                train=np.vstack([d for name,d in data.items() if name!=n])
                for model,c in [('age',[]),('prev',[2]),('current',[1]),('both',[1,2])]:
                    for cut in [.5,1.,2.]:
                        rows.append(dict(group=group,tracker=tr,route=n,model=model,cut=cut,**score(train,data[n],c,cut)))
    save('probability',rows)
