from controls import *
from anchor_scale import AnchorScale
def verify(n):
    a,init,st,w,acc,corr,_=load(n) if n in GT else cached(n)
    stream=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING)
    cal=AnchorScale(a['fb'])
    blocks=np.split(a['rows'].astype(float),a['cut'][:-1])
    path=[]
    def measure(i,j,K,g,v):
        return corr[i].copy() if np.isfinite(corr[i]).all() else None
    with patch.object(motion_bias,'image_correction',measure):
        for i,z in enumerate(init):
            if i==1:
                raw=stream.joint
                class Proxy:
                    def step(self,*args):return cal.step(raw,*args)
                    def __getattr__(self,key):return getattr(raw,key)
                stream.joint=Proxy()
            path.extend(stream.push(z,z,i,lambda:blocks[(i-2)//2]))
    ref=np.load('runs/'+n+'-'+PROPOSED+'.npz')['path']
    error=np.max(abs(np.asarray(path)-ref))
    print(n,error,flush=True)
    np.testing.assert_allclose(path,ref,rtol=0.,atol=1.e-7)
if __name__=='__main__':
    with ProcessPoolExecutor(2)as pool:list(pool.map(verify,GT+TEST))
