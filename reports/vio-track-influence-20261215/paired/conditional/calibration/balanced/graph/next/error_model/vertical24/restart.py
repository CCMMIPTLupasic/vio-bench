"""Start the post-graph estimator at different points of the same captured frontend.
Native poses and stereo data are fixed. Cold starts discard the prior IMU history.
These overlapping subtrajectories are sensitivity tests, not independent samples.
"""
from robust import *
from perturb import observe,raw,cv2
from tools.native_joint.gyro_tilt import GyroTilt
from tools.native_joint.streaming import TiltStream
import time,sys
def starts(a,duration,stride):
    t=a['native'][::2,0]
    return np.unique(t.searchsorted(t[0]+np.arange(0.,max(.01,t[-1]-t[0]-duration+1.),stride)))*2
def crop(a,k,duration):
    t=a['native'][k,0];finish=t+duration
    head=a['head'][:,0];idx=(head>=t)&(head<=finish)
    at=a['at'][idx].copy();at[at<t]=-np.inf
    b={key:a[key] for key in ('gt','lever','T','K')}
    b.update(head=a['head'][idx],at=at)
    stop=a['native'][:,0].searchsorted(at[-1])+1
    assert (stop-k)%2==1 and stop>k
    b['native']=a['native'][k:stop]
    mask=(a['stamps']>=t-.1)&(a['stamps']<=finish+.1)
    for key in ('stamps','rates','acc'):
        if key in a:b[key]=a[key][mask]
    return b,stop
def cold(a,k,duration):
    b,stop=crop(a,k,duration)
    b['projected']=a['projected'][k:stop]
    b['obs']={j-k:r for j,r in a['obs'].items() if k<=j<stop}
    ends=a['edges'][:,0]
    lo=ends.searchsorted(k+20);hi=ends.searchsorted(stop)
    offset=a['edges'][lo-1,1] if lo else 0
    b['edges']=a['edges'][lo:hi]-np.array([k,offset])
    b['pairs']=a['pairs'][offset:]
    return observe(b)
def warm(a,k,duration):
    b,stop=crop(a,k,duration)
    for key in ('pre','gyro'):b[key]=a[key][k:stop]
    for key in ('cov','visual','log'):b[key]=a[key][k//2:stop//2]
    # Keep the existing gyro course. Reset just GyroTilt, TiltStream and window priors.
    stream=GyroTilt();gravity=TiltStream(b['stamps'],b['acc'],3.,reference_tau_s=15.)
    post=[];tilt=[];y=[]
    for row,g in zip(b['pre'],b['gyro']):
        out=stream.advance(row,g[:4],g[4]>0,gravity.impulse)
        post.append(out)
        y.append(gravity.advance(out))
        tilt.append(np.r_[gravity.impulse,gravity.delta,gravity.up_sum,stream.delta])
    b.update(post=np.array(post),tilt=np.array(tilt),y=np.array(y))
    return b
def evaluate_restart(a):
    rows=[]
    def add(k,b):rows.append(evaluate(a,b,k))
    add('current',a['y']);add('no_vertical',a['post'])
    y=combined(a,metric=None);o=observations(a,y)
    add('tilt',y)
    add('band',combined(a,Vertical(smooth=.5,tau=15.),None))
    add('slow',combined(a,Vertical(strength=0.),None))
    for key,c,r in [('sq',Options(unc=2.),o),('lin',Options(),o),('bound',Options(unc=2.),clipped(o)),('fixed',Options(prior='fixed'),o)]:
        h,_=history(a,r,c,nlag=4)
        add(key,revise(y,h,0))
        add(key+'-mean',aggregate(y,h,4))
    return rows
def run_test(modes,durations,stride,folder,func=evaluate_restart):
    cv2.setNumThreads(1)
    (root/folder).mkdir(exist_ok=True)
    for v in ['main','wide']:
        for n in routes:
            for mode in modes:
                a=raw(n,v) if mode=='cold' else load(n,v)
                for duration in durations:
                    for k in starts(a,duration,stride):
                        path=root/folder/f'{mode}-{duration}-{n}-{v}-{k}.csv'
                        if path.exists():continue
                        if time.time()>1797547450:return
                        b=(cold if mode=='cold' else warm)(a,k,duration)
                        b.update(ds=n,variant=v)
                        if mode=='cold':np.testing.assert_allclose(publish(b,b['y']),b['p'],atol=2.e-7,rtol=0.)
                        result=[dict(case=f'{mode}-{duration}',rep=k,**r) for r in func(b)]
                        write(path,result)
                    print(n,v,mode,duration,len(starts(a,duration,stride)),flush=True)
if __name__=='__main__':
    run_test(['cold','warm'],[45,90],5.,'restart')
    stats=summarize('restart')
    for key in ['tilt','sq','sq-mean']:show(stats,key)
