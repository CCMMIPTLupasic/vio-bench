from common import *
from tools.native_joint.velocity_window import VelocityWindow
import time
def verify(a):
    w=VelocityWindow(a['stamps'],a['acc']);res=[];dur=[]
    for j,(p,g) in enumerate(zip(a['post'],a['gyro'])):
        i=max(0,(j-1)//2)
        C=a['cov'][i]
        t=time.perf_counter()
        res.extend(w.advance(p,g[:4],g[4]>0,a['log'][i,1],C if np.isfinite(C).all() else None))
        dur.append(1.e3*(time.perf_counter()-t))
    y=np.array(res);p=publish(a,y)
    with np.load(root/'frozen'/f"{a['ds']}-{a['variant']}-joint.npz") as z:
        print(a['ds'],a['variant'],'delta',np.max(abs(z['y']-y)),np.max(abs(z['p']-p)),'ms',np.round(np.percentile(dur,[50,95]),3),flush=True)
        for k,r in [('p',p),('y',y)]:np.testing.assert_allclose(z[k],r,rtol=0.,atol=1.e-8)
if __name__=='__main__':
    for v in ['main','wide']:
        for n in routes:verify(load(n,v))
