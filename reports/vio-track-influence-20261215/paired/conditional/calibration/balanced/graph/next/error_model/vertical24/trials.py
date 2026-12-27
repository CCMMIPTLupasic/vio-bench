"""Paired tests for the joint model with a fixed set of alternative priors."""
from joint_window import *
from perturb import run
from summarize import summarize,show
import sys
def variations(a,o):
    h=Options(unc=2.)
    yield 'full',h,o
    yield 'linear',Options(),o
    yield 'fixed',Options(prior='fixed'),o
    yield 'angle',replace(h,unc=0.),o
    yield 'scale',replace(h,prior='isotropic'),o
    yield 'diag',replace(h,prior='diag'),o
    yield 'no_gyro',replace(h,gyro=100.),o
    yield 'no_bias',replace(h,ba=.00001,bg=.00001),o
    yield 'short',replace(h,span=1.5),o
    yield 'long',replace(h,span=6.),o
    for mode in ('past','count','available','usable'):
        other=dict(o,r=prior(a,o['r'],mode))
        yield mode,replace(h,prior='isotropic'),other
    # Limit noise assigned to unobserved segments, cap high uncertainty.
    other=dict(o,r=o['r'].copy())
    other['r'][:,15]=np.clip(other['r'][:,15],.006,.024)
    yield 'bounded',h,other
def cases(a,store=False):
    y=combined(a,metric=None)
    o=observations(a,y)
    rows=[]
    def add(tag,z):
        rr=evaluate(a,z,tag)
        rows.append(rr)
        if store:np.savez_compressed(root/'paths'/f"{a['ds']}-{a['variant']}-{tag}.npz",p=publish(a,z),y=z)
    add('current',a['y']);add('tilt',y)
    for k,c,obs in variations(a,o):
        out=solve_all(a,obs,c)
        add(k,apply(y,out))
        if k=='full':
            add('step_only',apply(y,out,turn=0.))
            add('rot_only',apply(y,out,scale=0.))
            add('soft',apply(y,out,turn=.5,scale=.75))
            add('limit',apply(y,out,clip=.04))
            obs0=observations(a,a['y'])
            add('no_tilt_change',apply(a['y'],solve_all(a,obs0,c)))
    return rows
if __name__=='__main__':
    if len(sys.argv)==1:
        (root/'paths').mkdir(exist_ok=True)
        rows=[]
        for v in ['main','wide','recentB','wideB','recentA']:
            for n in routes:
                rows.extend(cases(load(n,v),v in ['main','wide']))
                write('variants.csv',rows)
                print(v,n,flush=True)
    else:
        folder='challenge'
        run(int(sys.argv[1]),['drop','noise','patch','acc','vibration','drift'],['main','wide'],folder,cases)
        stats=summarize(folder);show(stats,'full')
