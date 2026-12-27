from build import cv2,ROOT
from check_stream import *
import time
def measure(n):
    w=Replay(n,[421]);F=ForceIntegral(w.ref['stamps'],w.ref['acc'])
    s=Heading(w.K,w.T);tracker=Features()
    x=np.load('pairs/'+n+'.npz')['matches'];rows=[]
    for j,row in enumerate(w.b):
        m=None;dt=0.;size=0
        if not j%8:
            frame=cv2.imread(str(ROOT/n/f'{j:05d}-0.png'),0)
            start=time.perf_counter_ns()
            m=tracker.advance(frame)
            dt=1.e-6*(time.perf_counter_ns()-start)
            z=x[(x[:,0]==j//8-1)&(x[:,1]==j//8),2:]
            np.testing.assert_allclose(z,m)
            size=sum(v.nbytes for v in tracker.previous if v is not None)
        F.advance(row[0],R.from_quat(row[4:]))
        start=time.perf_counter_ns()
        s.advance(row,w.ref['pre'][j,1:4],w.raw[j-1]if j else None,F.impulse,F.second,m)
        end=time.perf_counter_ns()
        rows.append(dict(route=n,idx=j,ms=dt+1.e-6*(end-start),features_ms=dt,state_bytes=size,active=int(s.info is not None)))
    print(n,len(rows),flush=True)
    return rows
if __name__=='__main__':
    rows=sum(map(measure,FOUR),[]);save('runtime.csv',rows)
    for mode in ('all','key','other'):
        x=[r['ms']for r in rows if mode=='all'or (mode=='key')==(r['idx']%8==0)]
        print(mode,len(x),np.mean(x),np.percentile(x,[50,95,99]))
