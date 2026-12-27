"""One fixed temporal term, paired with the original on a stratified subset."""
from contrast import *
from confirm24 import simulate,CASES
import time,os
def run():
    cv2.setNumThreads(1)
    folder=root/'pairlink';folder.mkdir(exist_ok=True)
    for k in range(0,64,4):
        for case in CASES:
            for n in routes:
                for v in ('main','wide'):
                    path=folder/f'{case}-{v}-{k:03d}-{n}.csv'
                    if path.exists():continue
                    if time.time()>1797545800 or (root/'stop').exists():return
                    a=observe(simulate(raw(n,v),n,k,case));a.update(ds=n,variant=v)
                    y=next(y for key,y in candidates(a) if key=='middle-mild')
                    data=clipped(observations(a,y));cfg=Options(unc=2.)
                    t,ok,l,sig,x=quantities(a)
                    h=corrected_history(a,data,cfg,(t,ok,.5*(x+l),sig,x),source='graph',sigma=np.sqrt(.015**2+np.diff(x)**2),scheme='constant')
                    r=[]
                    for label,z in [('turn',a['y']),('observer',complete(a,y)),('continuity',aggregate(y,h,4))]:
                        r.append(dict(case=case,rep=k,**evaluate(a,z,label)))
                    write(path,r)
        print(k,time.time(),flush=True)
    print('FINISHED',flush=True)
if __name__=='__main__':run()
