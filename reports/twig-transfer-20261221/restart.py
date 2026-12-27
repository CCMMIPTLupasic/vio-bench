from supplement import *
def stereo(t,fit):
    o=[]
    for tag in ['all','pixel6']:
        h=ms.History()
        o.append(np.array([h.update(ti,f,.20,.30)[1] for ti,f in zip(t,fit[tag])]))
    a,b=o
    return np.where(a*b>0,np.sign(a)*np.minimum(abs(a),abs(b)),0.)
def restart(n):
    A,g,t,z=load(n);R=dict(np.load('data/'+n+'-eval.npz'))
    f=dict(np.load('fits/'+n+'-fit.npz'))
    np.testing.assert_allclose(f['t'][:len(g)],t[1:],rtol=0,atol=1.e-6)
    out=[]
    for frac in [0,.25,.5,.75]:
        j=int(len(g)*frac);k=2*j
        a=A.copy()
        for key in ('native','poses','gyro'):a[key]=A[key][k:]
        for key in ('log','cov'):a[key]=A[key][j:]
        start=t[j]
        ix=int(np.searchsorted(a['at'],start)) if j else 0
        for key in ('at','head'):a[key]=A[key][ix:]
        ref=dict(R,live=R['live'][ix:])
        a['s']=stereo(t[j+1:],{k:x[j:] for k,x in f.items()})
        if not j:np.testing.assert_allclose(A['s'],a['s'],atol=1.e-10)
        w=get_weights(t[j:],z[j:])
        v=options(a,g[j:],t[j:],z[j:])
        for name,(s,W) in {'strict':(a['s'],np.ones_like(w)),'median':v['unshrunk'],'joint':(v['unshrunk'][0],w),'pixel_joint':(v['pixel'][0],w)}.items():
            p=run(a,t[j:],s,W)
            if not j and name=='strict':validate(p,R['live'])
            h=score(ref,p);cnt,v2=independent(ref,p)
            assert h['paired']==cnt and abs(h['ape']-v2)<1.e-6
            if name=='strict':base=v2
            out.append(dict(route=n,model=name,fraction=frac,**h,pct=(v2/base-1)*100))
        print(n,frac,[round(float(o['pct']),2) for o in out[-4:]],flush=True)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(pool.map(restart,ROUTES),[])
    save('restart.csv',out)
