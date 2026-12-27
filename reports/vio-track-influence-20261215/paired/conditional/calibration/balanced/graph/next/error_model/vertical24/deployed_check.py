"""Sensor perturbations through the stream class with the deployed Python code."""
from confirm24 import simulate,CASES
from common import *
from score import load as raw
from run_stream import replay
import cv2,time,sys
def run(stride):
    cv2.setNumThreads(1)
    folder=root/'deployed';folder.mkdir(exist_ok=True)
    for k in range(0,64,stride):
        for case in CASES:
            for v in ['main','wide']:
                for n in routes:
                    path=folder/f'{case}-{v}-{k:03d}-{n}.csv'
                    if path.is_file():continue
                    if time.time()>1797545800:return
                    t0=time.perf_counter()
                    a=simulate(raw(n,v),n,k,case)
                    rows=[]
                    for profile,source,key in [('balanced-velocity','confirm','joint'),('balanced-observer','observer','middle-mild')]:
                        ref=next(r for r in read(root/source/path.name) if r['model']==key)
                        p,y,_=replay(a,profile)
                        r,_=score(n,a,p,y)
                        d=max(abs(float(ref[z])-float(r[z])) for z in r)
                        assert d<1.e-7,(profile,path.name,d)
                        rows.append(dict(ds=n,variant=v,case=case,rep=k,profile=profile,max_diff=d,**r))
                    write(path,rows)
                    print(path.name,round(time.perf_counter()-t0,2),flush=True)
if __name__=='__main__':run(int(sys.argv[1]))
