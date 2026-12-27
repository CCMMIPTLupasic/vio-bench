"""Use the existing checked turn gain unless two estimators corroborate speed dependence."""
from estimate import *
from replay import change
from score import score
import sys
def decide(data,h,threshold=3.,repeats=2):
    consecutive=0;last=0.
    path=[];flags=[]
    for t,_,_,_,_,_,gain in h:
        p=[];s=[]
        for method in ('graph','pnp'):
            v,w=estimate(mask(data[method],t,method))
            p.append(v);s.append(w)
        c0,c1=p[0][2],p[1][2]
        supported=(c0*c1>0 and abs(c0)>=threshold*s[0][1] and abs(c1)>=threshold*s[1][1]
                   and abs(c0-c1)<threshold*np.hypot(s[0][1],s[1][1]))
        consecutive=(consecutive+1 if c0*last>0 else 1) if supported else 0
        last=c0
        allow=consecutive>=repeats
        path.append(np.mean(p,axis=0) if allow else [0.,gain,0.,0.])
        flags.append(allow)
    return np.array(path),np.asarray(flags)
def run(n,variant):
    label=n+'-'+variant
    a=load(n,variant)
    data=dict(np.load(label+'-data.npz'))
    orig=np.load(folder.parent/(label+'-checked.npz'))
    h=orig['h']
    results=[]
    for threshold,repeats in [(3.,2),(3.,1),(2.,2)]:
        path,allowed=decide(data,h,threshold,repeats)
        if not np.any(allowed) and (threshold,repeats)!=(3.,2):
            p,y=orig['p'],orig['y']
        else:
            p,y,_=change(a,h,path,'switch')
        np.testing.assert_array_equal(p[:,0],orig['p'][:,0])
        if not np.any(allowed):np.testing.assert_allclose(p,orig['p'],atol=2.e-7,rtol=0.)
        q,tr=score(n,a,p,y)
        results.append(dict(ds=n,variant=variant,threshold=threshold,repeats=repeats,active=int(sum(allowed)),times=' '.join('%.3f'%v for v in h[allowed,0]),**q))
        if threshold==3 and repeats==2:np.savez_compressed(label+'-guard.npz',p=p,y=y,trace=tr,path=path,allowed=allowed)
        print(n,variant,threshold,repeats,int(sum(allowed)),round(q['ape'],6),round(q['end'],6),flush=True)
    write(label+'-guard.csv',results)
if __name__=='__main__':
    for v in ['main','wide']:run(sys.argv[1],v)
