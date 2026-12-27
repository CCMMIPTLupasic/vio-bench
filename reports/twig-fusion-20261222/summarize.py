from evaluate import main as score_all
from holdout import *
labels=dict(names,long='Ponds Long',penno='Penno Day',penno_night='Penno Night',ritten='Rittenhouse',hall_day='City Hall Day',hall_night='City Hall Night')
def summarize():
    score_all()
    rows=read('metrics')
    for n in GT+TEST:
        ok=[r for r in rows if r['route']==n]
        assert len(set(q['paired']for q in ok))==1
        assert len(set(q['poses']for q in ok))==1
        if n in GT:
            for a,b in [('base','pnp_only'),('avg20','depth_only')]:
                np.testing.assert_allclose(np.load('runs/'+n+'-'+a+'.npz')['path'],np.load('runs/'+n+'-'+b+'.npz')['path'],atol=1.e-9,rtol=0.)
    matched=[]
    for n in GT+TEST:
        stages=read('strict/'+n)
        tracks=[r for r in read('corners') if r['route']==n and r['kind']=='tracks']
        for q in tracks:
            a=[v for v in stages if v['frame']==q['frame']]
            if len(a)!=3:continue
            matched.append(dict(route=n,frame=q['frame'],**{v['kind']:float(v['share'])for v in a},tracks=float(q['share'])))
    save('selection',matched)
    stats=[]
    for n in GT+TEST:
        g=[r for r in matched if r['route']==n]
        stats.append(dict(route=n,frames=len(g),**{k:np.median(col(g,k))for k in ('valid','range','stable','tracks')}))
    save('selection_routes',stats)
    out=[]
    for test,ns in [('original',GT),('extra',TEST),('all',GT+TEST)]:
        def values(m,k='ape'):return np.array([float(next(t[k]for t in rows if t['route']==n and t['model']==m))for n in ns])
        for a,b in [('joint20','avg20'),('joint_early20','early20'),('joint','base'),('avg20','base'),('common','avg20'),('constant','avg20'),('early20','base'),('mask_equal','avg20'),('positive','base')]+[('joint20','no_'+c)for c in ['gyro','speed','pixel','depth']]:
            z=np.log(values(a)/values(b));rng=np.random.default_rng(42)
            lower,upper=100*np.expm1(np.percentile(rng.choice(z,size=(10000,len(ns))).mean(1),[2.5,97.5]))
            out.append(dict(group=test,model=a,ref=b,win=int((z<0).sum()),N=len(ns),relative=100*np.expm1(z.mean()),lo=lower,hi=upper,median=np.median(100*np.expm1(z))))
    save('comparisons',out)
    print('all summaries OK',flush=True)
if __name__=='__main__':summarize()
