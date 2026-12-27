from trials import *
import trials
from stereo_scale import StereoScale
class Standalone(StereoScale):
    def __init__(self,fb,mode):
        super().__init__(fb,min_per_quadrant=int(mode.removeprefix('gate')))
trials.Trial=Standalone
def check(n):
    x=inputs(n)
    for f in [0.,.5]:
        p,h=trial(x,'gate10',f)
        z=np.load(filename(n,'strict_signed',f,0)+'.npz')
        err=np.max(abs(z['path']-p))
        print(n,f,err,flush=True)
        np.testing.assert_allclose(z['path'],p,atol=1.e-6,rtol=0.)
        np.testing.assert_allclose(z['h'][:,1:7],h[:,1:7],atol=1.e-6,rtol=0.)
if __name__=='__main__':
    if len(sys.argv)>1:batch(ns,['gate5','gate20'])
    else:
        with ProcessPoolExecutor(2) as pool:list(pool.map(check,ns))
