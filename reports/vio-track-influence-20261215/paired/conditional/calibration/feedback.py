"""Use an older completed packet for the stereo support gate, then fit fresh evidence from raw d."""
from threading import local
import numpy as np
from metric_offset import OnlineOffset,solve_pair
from bias_tracks import relative_rotation

def install(cfg,fb,log):
    from tools.native_joint import online_runtime,stereo_input
    session=online_runtime.Session
    old_start=session.start
    old_frame=session.frame
    prior=stereo_input.StereoReader._prior
    ts=local()
    filt=OnlineOffset()
    shifts={};available={}
    source=[-1]

    def before(self,base,stamp,name):
        ts.stamp=int(stamp)
        return prior(self,base,stamp,name)
    def depth(disp,scale,*,fomo=False):
        assert not fomo and np.isclose(scale,fb)
        b=shifts[ts.stamp]
        raw=disp.astype(np.float32)/16.
        d=raw+np.float32(b)
        mask=(raw>.5)&(d>.05)
        Z=np.full(raw.shape,np.nan,np.float32)
        Z[mask]=fb/d[mask]
        return Z
    def begin(self,stamps,loader,pool):
        consumer=self.callback.consumer
        course=consumer.stream.course
        observe=consumer.observe
        keys=np.rint(np.asarray(stamps)*1.e9).astype(np.int64)
        def prepare(k):
            assert source[0]<k
            shifts[keys[k]]=float(filt.b)
            available[keys[k]]=source[0]
        self.freeze=prepare
        for k in range(min(len(keys),self.stereo_prefetch)):prepare(k)
        def measure(i):
            rows=observe(i).copy()
            clock=np.asarray(stamps[i:i+3],float)
            old=np.array([shifts[s] for s in keys[i:i+3]])
            age=max(available[s] for s in keys[i:i+3])
            assert age<i+2
            # Remove the previous correction used to admit current support.
            d=rows[:,6]*fb-old[rows[:,0].astype(int)]
            assert np.allclose(d*16,np.round(d*16),atol=.001)
            d=np.round(d*16)/16.
            votes=[]
            for j in (0,1):
                R=relative_rotation(clock[j],clock[j+1],course.stamps,course.omega,consumer.T)
                if R is None:continue
                for a,b,r in [(j,j+1,R),(j+1,j,R.T)]:
                    m=(rows[:,0]==a)&(rows[:,1]==b)
                    q=rows[m]
                    votes.append(solve_pair(q[:,2:4],q[:,4:6],d[m],consumer.K,r))
            b=filt.update(clock[-1],votes)
            source[0]=i+2
            log.write(' '.join(map(str,[i+2,b,len(filt.history),clock[-1],len(rows),age,*old]))+'\n')
            rows[:,6]=(d+b)/fb
            return rows[rows[:,6]>1.e-5]
        consumer.observe=measure
        return old_start(self,stamps,loader,pool)
    def frame(self,k):
        nxt=k+self.stereo_prefetch
        if nxt<len(self.stamps):
            pending=self.callback.consumer.pending
            while pending:pending.popleft().result()
            self.freeze(nxt)
        return old_frame(self,k)
    session.start=begin
    session.frame=frame
    stereo_input.StereoReader._prior=before
    stereo_input.metric_depth=depth
