"""Use TWIG gyro integration after its running offset compensation."""
from phase import *
def corrected(w):
    g=w.ref['gyro']
    q=R.from_quat(g[:,:4]);d=(q[:-1].inv()*q[1:]).as_rotvec()
    d[(g[:-1,4]==0)|(g[1:,4]==0)|~np.isfinite(w.raw).all(1)]=np.nan
    return d
def make(w,multi=False):
    n=w.n;raw=corrected(w);rows=[]
    for i in range(8 if multi else 1):
        a=inputs(n,w.ref,w.b,w.K,w.T,raw,i)
        rows+=a
    return sorted(rows,key=lambda x:int(x['j']))
def one(n):
    w=Replay(n);rows=make(w);save('corrected/'+n+'.csv',rows)
    fit=json.load(open('fit.json'))['far']
    w.evaluate('base')
    for tag in ('gyro','mixture','student','unit'):
        model='mixture'if tag=='unit'else tag
        f=dict(fit,c=0.)if tag=='unit'else fit
        delta=[change(r,'far',f,model)for r in rows]
        w.evaluate(tag,spin(w.b,rows,delta))
        save('corrected/'+n+'-ape.csv',w.results)
    return w.results
if __name__=='__main__':
    Path('corrected').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=2)as pool:save('corrected.csv',sum(pool.map(one,ALL[4:]+['sand','city','m3ed','ponds']),[]))
