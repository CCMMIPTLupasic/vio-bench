"""Measure sensitivity to a common depth shift with and without the selected temporal constraint."""
from contrast import *
import common_error,time
def solve(a):
    y=next(y for k,y in candidates(a) if k=='middle-mild')
    o=clipped(observations(a,y))
    t,ok,l,sig,x=quantities(a)
    h=corrected_history(a,o,Options(unc=2.),(t,ok,.5*(x+l),sig,x),source='graph',sigma=np.sqrt(.015**2+np.diff(x)**2),scheme='constant')
    yield 'observer',complete(a,y)
    yield 'continuity',aggregate(y,h,4)
def run():
    cv2.setNumThreads(1)
    common_error.outputs=solve
    folder=root/'linkwhole'
    folder.mkdir(exist_ok=True)
    for k in range(24):
        for v in ['main','wide']:
            for n in routes:
                a=raw(n,v);base=observe(a);base.update(ds=n,variant=v)
                nominal=dict(solve(base))
                t=a['native'][:,0]
                on=t[0]+8.+((k*7)%24+.5)/24*(t[-1]-t[0]-42.)
                for duration in [1.,4.,12.,30.]:
                    if time.time()>1797546000 or (root/'stop').exists():return
                    p=folder/f'whole-{duration:g}-{v}-{n}-{k:02d}.csv'
                    if p.exists():continue
                    rows=common_error.calculate(a,n,v,on,duration,'whole',.03,k,base,nominal)
                    write(p,rows)
        print(k,time.time(),flush=True)
    print('FINISHED',flush=True)
if __name__=='__main__':run()
