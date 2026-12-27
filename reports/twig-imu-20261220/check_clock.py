"""Sensitivity to how the cached MotionBias residuals are handled."""
from stress import *
def controls():
    rows=[]
    for n in routes:
        a=e.read(n)
        for x in [-20,20]:
            b=dict(a,stamps=a['stamps']+x*.001)
            with warnings.catch_warnings():
                warnings.filterwarnings('ignore',category=RuntimeWarning,message='.*encountered in matmul',module='.*motion_bias')
                p,steps,turns=e.stream(b,'B0')
            s=e.score(a,p); m,v=independent(a,p)
            assert m==s['paired'] and abs(v-s['ape'])<1e-8 and np.isfinite(p).all()
            name=item(n,('clockfixed',x,0))
            np.save(out/(name+'.npy'),p)
            row=dict(route=n,kind='clockfixed',level=x,seed=0,**s,updates=steps,ambiguous='',ratio='')
            write(out/(name+'.csv'),[row])
            print(n,x,s['ape'],turns,flush=True)
if __name__=='__main__':controls()
