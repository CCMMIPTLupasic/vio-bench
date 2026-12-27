"""Inject adaptation solely into the fixed-lag metric step. Read-only estimator inputs."""
import numpy as np
from metric_offset import OnlineOffset,solve_pair
from bias_tracks import relative_rotation

def calibrate(cfg,fb,log):
    from tools.native_joint import online_runtime
    start=online_runtime.Session.start
    def begin(session,stamps,loader,pool):
        consumer=session.callback.consumer
        course=consumer.stream.course
        observe=consumer.observe
        filt=OnlineOffset(cfg.get('horizon',10.),cfg.get('minimum',4),smooth=cfg.get('smooth',1.))
        def measure(i):
            # The observer runs exclusively in the serial packet worker.
            rows=observe(i)
            clock=np.asarray(stamps[i:i+3],float)
            votes=[]
            if 'constant' not in cfg:
                for j in (0,1):
                    R=relative_rotation(clock[j],clock[j+1],course.stamps,course.omega,consumer.T)
                    if R is None:continue
                    for a,b,r in [(j,j+1,R),(j+1,j,R.T)]:
                        if cfg.get('forward') and a>b:continue
                        if cfg.get('one') and (a!=0 or b!=1):continue
                        q=rows[(rows[:,0]==a)&(rows[:,1]==b)]
                        votes.append(solve_pair(q[:,2:4],q[:,4:6],q[:,6]*fb,consumer.K,r,**cfg.get('solver',{})))
            guess=filt.update(clock[-1],votes)
            offset=cfg.get('constant',guess)
            log.write(' '.join(map(str,[i+2,offset,len(filt.history),clock[-1],len(rows)]+
                          [p[0] if p else -99 for p in (votes+[None]*4)[:4]]))+'\n')
            if not offset:return rows
            rows=rows.copy()
            rows[:,6]+=offset/fb
            return rows[rows[:,6]>1.e-5]
        consumer.observe=measure
        return start(session,stamps,loader,pool)
    online_runtime.Session.start=begin
