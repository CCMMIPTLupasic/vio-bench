"""Replay the actual optional profile and time the post-graph CPU part."""
from common import *
from score import load as raw
from run_stream import replay
import cv2,time,sys
def validate(rounds=1):
    cv2.setNumThreads(1)
    rows=[]
    for rep in range(rounds):
        for v in ['main','wide']:
            for n in routes:
                a=raw(n,v)
                names=['balanced-turn-check','balanced-velocity','balanced-observer']
                offset=rep%3
                for label in names[offset:]+names[:offset]:
                    t=time.perf_counter()
                    p,y,_=replay(a,label)
                    elapsed=time.perf_counter()-t
                    model={'balanced-turn-check':'current','balanced-velocity':'joint','balanced-observer':'observer'}[label]
                    with np.load(root/'frozen'/f'{n}-{v}-{model}.npz') as z:
                        dev=np.max(abs(p-z['p']))
                        for k,b in [('p',p),('y',y)]:
                            np.testing.assert_array_equal(b[:,0],z[k][:,0])
                            np.testing.assert_allclose(b,z[k],atol=1.e-8,rtol=0.)
                    r,_=score(n,a,p,y)
                    rows.append(dict(ds=n,variant=v,rep=rep,profile=label,max_abs=dev,
                                     elapsed=elapsed,ms_per_frame=elapsed*1000./len(p),**r))
                    write('stream3.csv',rows)
                    print(n,v,rep,model,'%.4f %.2f %.2g'%(r['ape'],rows[-1]['ms_per_frame'],dev),flush=True)
if __name__=='__main__':validate(int(sys.argv[1]) if len(sys.argv)>1 else 1)
