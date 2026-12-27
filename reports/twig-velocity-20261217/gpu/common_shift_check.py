"""Common shift check. Paired signs on fixed positions and all qualifying timestamps."""
from link_validation import *
from contrast import source
import common_error
def solve(a):
    y=next(y for k,y in candidates(a) if k=='middle-mild')
    o=clipped(observations(a,y))
    c=Options(unc=2.)
    yield 'observer',complete(a,y)
    for k,j in [('packet','cauchy'),('graph','constant')]:
        h=corrected_history(a,o,c,quantities(a),source=k,sigma=.005,scheme=j)
        yield k,aggregate(y,h,4)
    h,_=history(a,dict(o,u=np.zeros_like(o['u'])),c,nlag=4)
    yield 'zero_dv',aggregate(y,h,4)
if __name__=='__main__':
    cv2.setNumThreads(1)
    common_error.outputs=solve
    folder=root/'shift'
    folder.mkdir(exist_ok=True)
    for k in range(0,24,2):
        for v in ['main','wide']:
            for n in routes:
                if time.time()>1797545700 or (root/'stop').exists():raise SystemExit
                a=raw(n,v);base=observe(a);base.update(ds=n,variant=v)
                nominal=dict(solve(base))
                t=a['native'][:,0]
                on=t[0]+8.+((k*7)%24+.5)/24*(t[-1]-t[0]-42.)
                for duration in [1.,4.,12.,30.]:
                    p=folder/f'whole-{duration:g}-{v}-{n}-{k:02d}.csv'
                    if p.exists():continue
                    rows=common_error.calculate(a,n,v,on,duration,'whole',.03,k,base,nominal)
                    write(p,rows)
        print(k,time.time(),flush=True)
    print('FINISHED',flush=True)
