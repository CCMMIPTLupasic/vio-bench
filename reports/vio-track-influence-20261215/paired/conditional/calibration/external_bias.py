from pathlib import Path
import numpy as np
def triangulate(u,v,d,K,rot,t):
    """Horizontal triangulation with a tracked right-from-left essential pose, known baseline length."""
    x=(u-K[0,2])/K[0,0]
    y=(v-K[1,2])/K[1,1]
    xr=x-d/K[0,0]
    a=rot[...,0,0]*x+rot[...,0,1]*y+rot[...,0,2]
    c=rot[...,2,0]*x+rot[...,2,1]*y+rot[...,2,2]
    return K[0,0]*(a-xr*c)/(xr*t[...,2]-t[...,0])
def install(fb,log):
    from tools.native_joint import online_runtime
    start=online_runtime.Session.start
    history=np.load(Path(__file__).parent/'external.npz')['history']
    def init(session,stamps,loader,pool):
        consumer=session.callback.consumer
        observe=consumer.observe
        K=consumer.K
        def corrected(i):
            rows=observe(i).copy()
            k=i+rows[:,0].astype(int)
            assert np.allclose(history[k,1]*1.e-9,np.asarray(stamps)[k],rtol=0.,atol=1.e-6)
            d=rows[:,6]*fb
            h=history[k]
            new=triangulate(rows[:,2],rows[:,3],d,K,h[:,2:11].reshape(-1,3,3),h[:,11:])
            rows[:,6]=new/fb
            log.write(f'{i+2} {float(np.median(new-d)) if len(d) else 0} {len(new)} {stamps[i+2]} 0\n')
            return rows[(rows[:,6]>1.e-5)&np.isfinite(rows[:,6])]
        consumer.observe=corrected
        return start(session,stamps,loader,pool)
    online_runtime.Session.start=init
