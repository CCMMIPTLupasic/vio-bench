from validate_ct import *
from tools.native_joint.joint_disparity import JointDisparity
def case(item):
    n,mode,shift=item
    a=load(n)
    if shift:
        for key,z in a['obs'].items():
            v=z.astype(float);v[:,6]+=shift/routes[n][0]
            assert np.min(v[:,6],initial=1.)>0.
            a['obs'][key]=v
    evaluate(n,a,mode,label=f'shift{shift:+.1f}' if shift else 'repo')
if __name__=='__main__':
    modes=sys.argv[1:] or ['base','apply','joint','local','reset','offset','shared']
    cases=[(n,m,d) for d in (0,-.5,.5) for m in modes if not d or m in ('joint','base','apply','offset','expect','sign','shrink','alljoint','allbase') for n in routes]
    with ProcessPoolExecutor(2) as pool:list(pool.map(case,cases))
