from gravity import *
def try_ref(ds):
 a=data(ds);z=np.load(ds+'.npz');raw=z['raw'];pre=prep(a,raw)
 for start in [5,10,15,20,25,30,45,60]:
    rv=rotation(a,raw,pre,start=start,exact=False)
    y=apply(raw,rv)
    r=estimate(a['native'],raw,1,'robust')
    t=a['native'][:,0]
    dist=np.linalg.norm(a['native'][:,1:4]-a['native'][np.maximum(0,t.searchsorted(t-1.,side='right')-1),1:4],axis=1)
    pct=dist**2/(1.+dist**2)
    for mode,weight in [('none',0),('all',1),('confidence',pct),('distance',dist**4/(1.+dist**4))]:
        p=propagate(a,raw,y,1+weight*(r-1))
        yield (start,mode),metric(a,p)
if __name__=='__main__':
 t=[dict(try_ref(n)) for n in DS]
 for key in t[0]:
    if key[1] in ('none','distance') or key[0]==15:print(key,*[round(d[key],4) for d in t])
