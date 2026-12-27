"""Frozen check for the visual-scale model. Same thresholds, gain, calibration and filter on every route."""
from restarts import reset
from evidence import *
def offsets(n,w,k,phase=0):
    p=(phase+k)%8
    filename='pairs/'+n+'.npz' if p==0 else 'shift/'+n+str(p)+'.npz'
    a=np.load(filename)['matches']
    a=a[(a[:,1]-a[:,0])==1].copy();a[:,:2]-=(phase+k)//8
    return inputs(n,w.ref,w.b,w.K,w.T,w.raw,phase,a)
def policy(rows):
    fit=json.load(open('fit.json'))['far'];ref=json.load(open('ref.json'))
    p=probability(rows,ref)
    dg=np.array([change(r,'far',fit,'gyro')for r in rows])
    dv=np.array([change(r,'far',fit,'mixture')for r in rows])-dg
    return p,dg,dv
def one(job):
    n,f=job
    if f:
        w,k=reset(n,f);ph=(-k)%8
    else:w,k=Replay(n,[421]),0;ph=0
    opts={};stats=[]
    for i in range(8 if n in FOUR else 1):
        a=offsets(n,w,k,(ph+i)%8)
        p,dg,dv=policy(a)
        stats.append(dict(route=n,start=f,phase=i,n=len(p),hits=int(np.count_nonzero(dg)),weight=np.mean(p[dg!=0])if np.any(dg!=0)else 0.,angle=np.sum(p*(dg+dv))))
        opts[i]=(a,p,dg,dv)
    def single(tag,v):
        w.evaluate(tag,spin(w.b,opts[0][0],v))
    w.evaluate('base')
    a,p,dg,dv=opts[0]
    single('visual',p*(dg+dv));single('control',p*dg)
    if n in FOUR:
        allrows=sum([v[0]for v in opts.values()],[])
        for tag,l in [('average',1.),('avg_gyro',0.)]:
            change=np.concatenate([p*(g+l*v)for _,p,g,v in opts.values()])/8.
            w.evaluate(tag,spin(w.b,allrows,change))
    for r in w.results:r.update(start=f,pct=100*(r['ape']/w.expected[421]-1))
    save('stress/'+n+str(f)+'.csv',w.results);return w.results,stats
if __name__=='__main__':
    Path('stress').mkdir(exist_ok=True)
    jobs=[(n,f)for f in [0,.25,.5,.75]for n in ALL]
    with ProcessPoolExecutor(max_workers=3)as pool:
        a,b=zip(*pool.map(one,jobs));save('stress.csv',sum(a,[]));save('stress_stats.csv',sum(b,[]))
