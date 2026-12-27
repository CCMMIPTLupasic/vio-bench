from blend import *
import time
def gen(job):
    n,i=job
    out=Path('shift/'+n+str(i)+'-obs.csv')
    if not out.exists():
        a,b,K,T,raw=material(n)
        if i and not Path('shift/'+n+str(i)+'.csv').exists():
            for _ in range(180):
                if Path('shift/'+n+str(i)+'.csv').exists():break
                time.sleep(3)
        rows=inputs(n,a,b,K,T,raw,i)
        save(out,rows)
        save('shift/'+n+str(i)+'-judge.csv',labels(n,a,b,raw,rows))
    return read(out)
def one(job):
    n,i=job
    f=Path('shift/'+n+str(i)+'-ape.csv')
    if f.exists():return read(f)
    obs=gen(job)
    w=Replay(n,[421]);fit=json.load(open('fit.json'))['far']
    for model in ['mixture','gyro']:
        delta=[change(r,'far',fit,model)for r in obs]
        w.evaluate(model,spin(w.b,obs,delta))
    for r in w.results:r.update(phase=i,base=w.expected[421],active=sum(float(v['speed'])>=.5 and np.isfinite(float(v['far']))for v in obs))
    save(f,w.results);return w.results
def merged(n):
    rows=sum([gen((n,i))for i in range(8)],[])
    return sorted(rows,key=lambda x:int(x['j']))
def ensemble(n):
    w=Replay(n);rows=merged(n);fit=json.load(open('fit.json'))['far']
    for model in ['mixture','gyro','student']:
        delta=np.array([change(r,'far',fit,model)for r in rows])/8.
        w.evaluate(model,spin(w.b,rows,delta))
    save('shift/'+n+'-average.csv',w.results);return w.results
if __name__=='__main__':
    jobs=[(n,i)for i in [0,4,2,6,1,3,5,7]for n in ('sand','ponds','m3ed','city')]
    with ProcessPoolExecutor(max_workers=2)as pool:
        save('phase.csv',sum(pool.map(one,jobs),[]))
        save('average.csv',sum(pool.map(ensemble,FOUR),[]))
