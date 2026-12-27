"""Instrument only the packet membership. Solver, feedback and metric step unmodified."""
from pathlib import Path
import numpy as np
import os,types
from guard import decide,combine
from bias_tracks import relative_rotation

def clone(fn,**kw):
    return types.FunctionType(fn.__code__,dict(fn.__globals__,**kw),fn.__name__,fn.__defaults__,fn.__closure__)

def install(mode):
    from tools.native_joint import sparse_frontend,online_runtime
    assert mode in ('singleBlend','singleOne')
    original=sparse_frontend.install
    start=online_runtime.Session.start
    store={}
    log=(Path(os.environ['ONLINE_TMP'])/'gyro.txt').open('w',buffering=1)
    def begin(session,stamps,loader,pool):
        consumer=session.callback.consumer
        store.update(course=consumer.stream.course,T=consumer.T)
        return start(session,stamps,loader,pool)
    def setup(slam):
        original(slam)
        model=slam.joint_revision_model
        legacy=not hasattr(model.buffer,'measure_packet')
        if legacy:
            import packet_motion
            measure=packet_motion.measure_packet
        else:measure=model.buffer.measure_packet
        packet=measure.__globals__['packet_membership']
        origin=packet.__globals__['fit_groups']
        rotation={}
        def evaluate(pair,K,width,height):
            R=rotation['R']
            if R is None:return origin(pair,K,width,height)
            result=decide(pair,K,width,height,R,origin.__globals__['initial_pose'],origin.__globals__['metric_points'])
            if result is None:return origin(pair,K,width,height)
            v,g,stats=result
            m,active,alpha,change=combine(v,g,stats,K[0,0],single=mode=='singleOne')
            assert np.isfinite(m).all() and (m>=0).all() and (m<=1.000001).all()
            log.write(' '.join(map(str,[rotation['frame'],rotation['t'],len(m),*stats,alpha,change]))+'\n')
            return m,v[1],active
        updated=clone(measure,packet_membership=clone(packet,fit_groups=evaluate))
        def update(s,start):
            frames=s.jj[start:]
            if not len(frames):return measure(s,start)
            k=int(frames.max())
            if k<=0:return measure(s,start)
            t0,t1=float(s.tlist[k-1]),float(s.tlist[k])
            course=store['course']
            R=relative_rotation(t0,t1,course.stamps,course.omega,store['T'])
            rotation.update(R=R,frame=k,t=t1)
            return updated(s,start)
        if legacy:packet_motion.measure_packet=update
        else:model.buffer.measure_packet=update
        print('INSTALLED',mode,flush=True)
    sparse_frontend.install=setup
    online_runtime.Session.start=begin
