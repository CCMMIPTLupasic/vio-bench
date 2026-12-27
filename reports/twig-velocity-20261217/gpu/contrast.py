"""Decompose the on-stream estimator at fixed graph and fixed pose times."""
from gate_es import *
from tools.native_joint.gyro_tilt import GyroTilt
from tools.native_joint.streaming import TiltStream
from perturb import observe,raw,cv2
from coupling import corrected_history,quantities
import sys
def source(base,n):
    if n in routes:
        a=observe(raw(n,'main'))
    else:
        folder=base/('capture' if n in ('grass1','grass2','rough') else 'extra')/n
        x=folder/(n+'-singleobserver-capture')
        with np.load(x/'window-input.npz') as z:a=dict(z)
        with np.load(folder/(n+'.npz')) as z:
            a.update(gt=z['gt'],lever=z['lever'])
        a['live']=np.loadtxt(x/'live.txt')[:,:8]
        base_tilt=TiltStream(a['stamps'],a['acc'],3.,reference_tau_s=15.)
        a['y']=np.stack([base_tilt.advance(row) for row in a['post']])
    a.update(ds=n,variant='main')
    return a
def stage(a):
    rows=[]
    def add(name,y):
        rows.append(evaluate(a,y,name))
    axis=R.from_quat(a['pre'][0,4:]).apply(-a['T'][:3,1])
    model=GyroTilt()
    add('post_without_acc',np.stack([model.advance(p,g[:4],g[4]>0,axis if i else np.zeros(3)) for i,(p,g) in enumerate(zip(a['pre'],a['gyro']))]))
    add('course_and_tilt',a['post'])
    add('turn-check',a['y'])
    y=corrected(a,'half')
    add('vertical',y)
    add('velocity',complete(a,y))
    z=prep(a);d0=parameters('half').delta(z)
    d,b=predict_es(a,z,replace(round_es,span=6.5))
    w=weights(z,'mild',d-d0,gate_inputs(a,z),b)
    obs=rotate(a['post'],d0+w[:,None]*(d-d0))
    add('observer_tilt',obs)
    final=complete(a,obs)
    add('observer',final)
    if 'live' in a:
        predicted=publish(a,final)
        np.testing.assert_array_equal(predicted[:,0],a['live'][:,0])
        maxdiff=norm(predicted[:,1:4]-a['live'][:,1:4]).max()
        print('maxdiff',a['ds'],maxdiff,flush=True)
        assert maxdiff<1e-6
    cfg=Options(unc=2.)
    data=clipped(observations(a,obs))
    def solve(tag,o,c):
        h,_=history(a,o,c,nlag=4)
        add(tag,aggregate(obs,h,4))
    solve('no_force_factor',data,replace(cfg,accel=np.inf))
    solve('zero_dv',dict(data,u=np.zeros_like(data['u'])),cfg)
    solve('no_gyro_factor',data,replace(cfg,gyro=np.inf))
    solve('fixed_noise',data,replace(cfg,prior='fixed'))
    solve('fixed_length',data,replace(cfg,unc=0.))
    solve('fixed_angle',data,replace(cfg,prior='isotropic'))
    solve('no_shared_bias',data,replace(cfg,ba=1.e-6,bg=1.e-6))
    for src,weight in [('packet','cauchy'),('graph','constant')]:
        h=corrected_history(a,data,cfg,quantities(a),source=src,sigma=.005,scheme=weight)
        add(src+'_link',aggregate(obs,h,4))
    print(a['ds'],[(r['model'],round(float(r['ape']),5)) for r in rows],flush=True)
    return rows
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in sys.argv[1:] or routes:
        write('contrast-'+n+'.csv',stage(source(root.parent,n)))
