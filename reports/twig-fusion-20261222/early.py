"""Re-estimate KLT translations and motion calibration with radius-20 depth from the first step."""
from holdout import *
from inputs import NEW
def prepare(n,inputs):
    a,old,st,w,acc,_,meta=inputs
    val=a['rows'].astype(float);val[:,6]=meta[:,-1]/a['fb']
    init,ok=initialize(dict(a,stamps=st,rates=w,acc=acc),np.split(val,a['cut'][:-1]))
    root=P/'external/frames' if n in NEW else P.parent/'twig-scale-night-20261221/frames'
    @lru_cache(maxsize=3)
    def frame(i):
        im=cv2.imread(str(root/n/f'{i:05d}-0.png'),0)
        assert im is not None
        return im
    corr=np.full((len(init),3),np.nan)
    course=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING).course
    fn=motion_bias.image_correction
    def capture(i,j,K,g,v):
        assert j==i+2
        value=fn(frame(i),frame(j),K,g,v)
        if value is not None:corr[i]=value
        return value
    with patch.object(motion_bias,'image_correction',capture):
        for i,z in enumerate(init):course.advance(z,z,i)
    np.savez_compressed('early/'+n+'.npz',init=init,corr=corr,ok=ok)
if __name__=='__main__':
    Path('early').mkdir(exist_ok=True)
    for n in GT+TEST:
        x=load(n)if n in GT else cached(n)
        if not Path('early/'+n+'.npz').exists():prepare(n,x)
        z=np.load('early/'+n+'.npz')
        for k in ('early20','joint_early20'):
            if not Path('runs/'+n+'-'+k+'.csv').exists():
                run(n,k,(x[0],z['init'],*x[2:5],z['corr'],x[-1]))
