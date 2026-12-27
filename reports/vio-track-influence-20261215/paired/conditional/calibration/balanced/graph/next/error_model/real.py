import sys
import time
import cv2
from angular import *
from score import score
from run_stream import replay
from tools.native_joint.turn_check import CheckedTurn

def run(n,mode):
    a=load(n,mode)
    ref=np.load(root/(n+'-'+mode+'-combined.npz'))
    recorded=[]
    fn=CheckedTurn.packet
    def track(self,*args):
        t=time.perf_counter()
        fn(self,*args)
        recorded.append(time.perf_counter()-t)
    CheckedTurn.packet=track
    try:
        p,y,h=replay(a,'balanced-turn-check')
    finally:
        CheckedTurn.packet=fn
    np.testing.assert_array_equal(p[:,0],ref['p'][:,0])
    np.testing.assert_array_equal(y[:,0],ref['y'][:,0])
    np.testing.assert_allclose(h[:,:6],ref['h'][:,:6],atol=1.e-7)
    if n!='rosario':
        np.testing.assert_allclose(p,ref['p'],atol=1.e-7,rtol=0.)
    np.savez_compressed(here/f'{n}-{mode}-checked.npz',p=p,y=y,h=h)
    result=[]
    for tag,b,c,d in [('turn',ref['p'],ref['y'],ref['h']),('checked',p,y,h)]:
        row,_=score(n,a,b,c)
        if n=='rosario':
            j,i=pairs(b[:,0],a['gt'])
            z=b[j,1:4]+Rotation.from_quat(b[j,4:]).apply(a['lever'])
            row['angle']=direction(None,z,b[j,0]-b[0,0],(120,140),(180,187))
        else:row['angle']=None
        active=d[d[:,-1]!=0]
        result.append(dict(ds=n,mode=mode,method=tag,updates=len(active),first=active[0,0] if len(active) else None,gain=np.mean(active[:,-1]) if len(active) else 0.,**row,extra_ms=1000*sum(recorded)/len(a['native']) if tag=='checked' else 0.))
    print(n,mode,*[round(x['ape'],6) for x in result],round(result[1]['extra_ms'],3),flush=True)
    return result

if __name__=='__main__':
    cv2.setNumThreads(1)
    n=sys.argv[1]
    save(n+'-result.csv',run(n,'main')+run(n,'wide'))
