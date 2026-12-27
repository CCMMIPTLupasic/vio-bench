"""Inject known errors only into the added gyro branch, keeping the upstream TWIG replay unchanged."""
from stress import policy
from blend import *
def inject(w,bias,factor):
    # Constant bias on the IMU axis nearest to the initial estimated vertical.
    u=axes(w.ref,w.b)['comp']
    vertical=R.from_quat(w.b[16,4:]).inv().apply(u[16])
    axis=np.zeros(3);i=np.argmax(abs(vertical));axis[i]=np.sign(vertical[i])
    return (1.+factor)*w.raw+np.deg2rad(bias)*np.diff(w.b[:,0])[:,None]*axis
def one(n):
    w=Replay(n,[421]);trace=[]
    for b,f in [(0,0),(.1,0),(-.1,0),(.5,0),(-.5,0),(0,.01),(0,-.01)]:
        raw=inject(w,b,f)
        rows=inputs(n,w.ref,w.b,w.K,w.T,raw)
        p,dg,dv=policy(rows)
        x=p*(dg+dv)
        w.evaluate(str((b,f)),spin(w.b,rows,x))
        a=w.results[-1]
        a.update(bias=b,factor=f,weight=np.mean(p[dg!=0])if np.any(dg!=0)else 0.,turn=x.sum(),pct=100*(a['ape']/w.expected[421]-1))
        save('trace/'+n+'-bias.csv',w.results)
    return w.results
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2)as pool:save('bias.csv',sum(pool.map(one,FOUR+ALL[4:]),[]))
