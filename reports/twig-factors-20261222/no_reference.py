"""Sand 2 has no public pose ground truth. Evaluate prequential agreement only."""
import held,optical
from reproduce import *
from signals import save
from transport import measured,rms
from clocks import FIX
from scipy.spatial.transform import Rotation as R
from fresh_run import streaming,initialize,TUNING
import cv2
def blind(n):
    optical.data=held.get
    optical.process(n)
    a=held.get(n);t=a['t']
    vis=np.load('optical/'+n+'.npz')['pnp'][:,:3]
    pred=delay(t,a['stamps'],a['rates'],vis)
    obs=np.split(a['rows'].astype(float),a['cut'][:-1])
    lag=pred[:,0]
    np.save('held/'+n+'-clock.npy',pred)
    rows=[]
    for arm,d in [('base',0*lag),('online',lag),('image',0*lag+FIX),('reverse',0*lag-FIX)]:
        b=a.copy()
        if arm=='online':b['stamps'],b['rates'],b['acc']=retime(t,a['stamps'],a['rates'],a['acc'],d)
        else:b['stamps']=a['stamps']-d[0]
        init,used=initialize(b,obs)
        state=streaming.PoseStream(b['T'],b['K'],b['stamps'],b['rates'],b['acc'],tuning=TUNING)
        out=[]
        for i,x in enumerate(init):
            frame=cv2.imread(str(held.FR/n/f'{i:05d}-0.png'),0)
            out.extend(state.push(x,x,frame,lambda:obs[(i-2)//2]))
        assert len(out)==len(t)and np.isfinite(out).all()
        np.savez_compressed(f'held/unlabeled-{n}-{arm}.npz',base=np.array(out),init=init,valid=used)
        m=(pred[:,2]>0)&(t[:-1]-t[0]>=10.)
        err=np.rad2deg((measured(a,d)[m]*R.from_rotvec(vis[m]).inv()).magnitude())
        rows.append(dict(route=n,model=arm,poses=len(out),valid=used.sum(),compared=len(err),end_ms=1e3*d[-1],
                         median_deg=np.median(err),p90_deg=np.percentile(err,90),rms_deg=rms(err)))
    save('blind.csv',rows)
if __name__=='__main__':blind('sand2')
