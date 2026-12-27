"""Streaming course-only intervention. Stored graph, packet gyro and observations stay fixed."""
from estimate import *
from tools.native_joint.streaming import CourseStream
from tools.native_joint.turn_gain import TurnGain
from run_stream import replay
from score import score
from scipy.spatial.transform import Rotation
import cv2,sys

def tables(data,h):
    log=[];plans={}
    for model,terms,walk in [('linear','k',0.),('walk','k',1.e-5),('speed','kc',1.e-5),('lag','kd',1.e-5),('full','kcd',1.e-5)]:
        path=[]
        for t,_,_,_,_,_,gain in h:
            fit=[]
            for name in ('graph','pnp'):
                z=mask(data[name],t,name)
                assert len(z)>=10
                p,s=estimate(z,terms,walk)
                fit.append(p)
                log.append(dict(model=model,source=name,t=t,approved=int(gain!=0),b=p[0],k=p[1],c=p[2],d=p[3],sk=s[0],sc=s[1],sd=s[2],**stats(z)))
            avg=np.mean(fit,axis=0)
            if model=='linear' and gain!=0:np.testing.assert_allclose(avg[1],gain,atol=2.e-7)
            path.append(avg)
        plans[model]=np.array(path)
    return plans,log

def change(a,h,path,mode):
    normal=CourseStream._interval;correct=TurnGain.correct
    x=a['native'];t=x[:,0];axis=a['T'][:3,1]
    omega=np.einsum('ij,j->i',a['rates'],axis)
    gyro=omega[a['stamps'].searchsorted(t,side='right')-1]
    logs=[]
    def interval(self,t0,t1):
        raw,packet,heading=normal(self,t0,t1)
        if self.anchor is None:return raw,packet,heading
        idx=self.count-1
        assert abs(self.changed_at-t[0]-h[idx,0])<1.e-6 and self.changed_at<=t0
        if mode=='gated' and not h[idx,-1]:
            self.turn.gain=0.
            return raw,packet,heading
        i=t.searchsorted(t0); j=i+1
        assert t[j]==t1
        b,k,c,d=path[idx];dt=t1-t0
        v=np.linalg.norm(x[j,1:4]-x[i,1:4])/dt
        delta=gyro[j]-gyro[i]
        gain=float(np.clip(k+c*v,-.10,.10))
        logs.append([v,gain,c*v,d*delta])
        # Feed the bias-corrected packet unchanged to the original joint estimator.
        if mode=='replace':
            self.turn.gain=0.
            v0=heading.as_rotvec()
            target=(raw.as_rotvec()@axis)*(1+gain)+b*dt+d*delta
            heading=Rotation.from_rotvec(v0+(target-v0@axis)*axis)
        else:
            self.turn.gain=gain
            if d!=0:
                heading=Rotation.from_rotvec(heading.as_rotvec()+axis*(d*delta))
        return raw,packet,heading
    # TurnGain.update is called after the current frame. The interval hook
    # supplies the next gain using the latest completed update.
    CourseStream._interval=interval
    try:p,y,_=replay(a,'balanced-turn')
    finally:CourseStream._interval=normal
    return p,y,np.asarray(logs).reshape(-1,4)

def run(n,variant):
    a=load(n,variant)
    data=series(a)
    label=n+'-'+variant
    np.savez_compressed(label+'-data.npz',**data)
    with np.load(folder.parent/(label+'-checked.npz')) as orig:
        h=orig['h'];base=orig['p'];settled=orig['y']
    plans,log=tables(data,h)
    write(label+'-updates.csv',log)
    np.savez_compressed(label+'-plans.npz',**plans)
    rows=[]
    def save(kind,p,y,used):
        np.testing.assert_array_equal(p[:,0],base[:,0])
        np.testing.assert_array_equal(y[:,0],settled[:,0])
        assert np.isfinite(p).all()
        r,tr=score(n,a,p,y)
        rows.append(dict(ds=n,variant=variant,model=kind,used=len(used),clips=int(sum(abs(used[:,1])>=.10)),**r))
        print(label,kind,round(r['ape'],6),round(r['end'],6),len(used),flush=True)
        np.savez_compressed(label+'-'+kind+'.npz',trace=tr)
    save('checked',base,settled,np.empty((0,4)))
    for kind in ['gated','full','lag','speed','walk','linear','replace']:
        p,y,used=change(a,h,plans.get(kind,plans['full']),kind)
        if kind=='gated' and not np.any(h[:,-1]):np.testing.assert_allclose(p,base,rtol=0.,atol=2.e-7)
        save(kind,p,y,used)
    write(label+'-results.csv',rows)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for v in ('main','wide'):run(sys.argv[1],v)
