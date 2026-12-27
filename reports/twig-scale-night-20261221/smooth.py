"""Small alternative requiring agreement from acceleration."""
from extended import *
import hybrid,novel
import inspect
dst=Path('smooth');dst.mkdir(exist_ok=True)
def terms(t,f):
    return np.c_[t,get_cues(t,f,.20,.30),get_cues(t,f,.20,0.)]
def gated(a,cue,power,bounded=False):
    def weight(safe,free,imu,mode):
        if imu*free<=0.:return 0.
        return (safe if bounded else free)*imu**power/(imu**power+.005**power)
    with patch.object(hybrid,'combine',weight):return capped(a,cue,'soft')
def models(a,q):
    yield 'standard',capped(a,q,'soft')
    yield 'motion2',gated(a,q,2)
    yield 'motion4',gated(a,q,4)
    yield 'cautious',gated(a,q,2,True)
def validate(n):
    f=dict(np.load(folder/(n+'-fit.npz')))
    a=load(n);rows=[]
    for tag,(p,s) in models(a,terms(f['t'],f)):
        rows.append(score(n,a,tag,p))
        if tag=='motion2':e.validate(p,np.load('paths/'+n+'-rule-imu-1.0.npz')['p'])
        if tag=='standard':e.validate(p,np.load('paths/'+n+'-extended20.npz')['p'])
        np.savez_compressed('paths/'+n+'-smooth-'+tag+'.npz',p=p,s=s)
    print(n,[round(float(r['ape']),3) for r in rows],flush=True)
    return rows
def raw(n,D,obs):
    return dict(all=estimate(n,D,obs,{}),pixel6=estimate(n,D,obs,dict(parallax=6)))
def run(n,kind,rep,sign):
    fn=dst/f'{n}_{kind}_{rep:03d}_{sign}.json'
    if fn.is_file():return
    st=time.time()
    with patch.object(novel,'estimates',raw):
        a,b,t,f,params=novel.scenario(n,kind,rep,sign)
    prev=json.loads((Path('novel')/fn.name).read_text())[0]
    base=e.score(a,b)['ape'];rows=[]
    assert abs(base-prev['base'])<1.e-7
    for tag,(p,s) in models(a,terms(t,f)):
        r=e.score(a,p)
        if tag=='standard':assert abs(r['ape']-prev['ape'])<1.e-7
        rows.append(dict(**params,method=tag,ape=r['ape'],along=r['along10'],across=r['across10'],effect=100*abs(s[:,-1]).mean(),base=base,pct=100*(r['ape']/base-1)))
    tmp=fn.with_suffix('.tmp');tmp.write_text(json.dumps(rows,allow_nan=False));tmp.replace(fn)
    print(time.strftime('%H:%M:%S'),fn.stem,round(time.time()-st,2),[round(float(x['pct']),2) for x in rows],flush=True)
if __name__=='__main__':
    save('smooth-clean.csv',sum(map(validate,routes),[]))
    for rep in range(32):
        for kind in novel.types:
            for n in novel.confirm.cases:
                for s in (-1,1):
                    if (dst/'stop').exists():raise SystemExit()
                    run(n,kind,rep,s)
