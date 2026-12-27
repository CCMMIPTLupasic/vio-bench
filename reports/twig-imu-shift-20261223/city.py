from pathlib import Path
import numpy as np,os,cv2,sys
from concurrent.futures import ProcessPoolExecutor
cv2.setNumThreads(1)
def case(n):
    src=Path('../twig-prob-20261221')
    if n in ('ponds','sand','m3ed','city'):
        D=dict(np.load(src/f'inputs/{n}-ref.npz'))
        O=np.load(src/f'inputs/{n}-obs.npz')
        D.update(K=O['K'],T=O['T'],rows=O['rows'],cut=O['cut'],rates=O['rates'][:len(D['stamps'])])
    else:D=dict(np.load(src/f'extra/{n}.npz'))
    cached=np.load('../twig-factors-20261222/rebuild/'+n+'-base.npz')
    root=Path(os.environ['FRAMES'])/n
    imu=np.load(root/'imu.npz');fb=float(imu['fb'])
    N=len(cached['init']);np.testing.assert_allclose(imu['clock'][:N],cached['init'][:,0],rtol=0.,atol=1.e-6)
    st=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=2)
    cut=D['cut'][:N//2];o=D['rows'][:cut[-1]]
    start=np.repeat(np.arange(len(cut))*2,np.diff(np.r_[0,cut]))
    s=start+o[:,0].astype(int);t=start+o[:,1].astype(int)
    target=np.zeros(len(o));ref=np.zeros(len(o))
    for k in range(N):
        z=st.compute(*[cv2.imread(str(root/f'{k:05d}-{i}.png'),0) for i in [0,1]])/16.
        for index,at,out in ((s,2,ref),(t,4,target)):
            rows=np.flatnonzero(index==k)
            x,y=np.rint(o[rows,at:at+2]).astype(int).T
            ok=(x>=0)&(x<640)&(y>=0)&(y<400)
            Z=z[y[ok],x[ok]]
            out[rows[ok]]=np.where(Z>2,Z+1.5,0.)
    delta=abs(ref-o[:,6]*fb)
    print(n,len(o),delta.max(),np.mean(delta<1.e-4),np.mean(target>0),flush=True)
    np.savez_compressed('data/klt-'+n+'.npz',**{k:D[k]for k in ('K','T','stamps','rates','acc','gt')},obs=o,target=target,cut=cut,fb=fb,init=cached['init'],bias=cached['bias'],live=cached['base'],check=delta)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(case,sys.argv[1:] or ['long','spot_easy','spot_hard','sand','ponds','m3ed']))
