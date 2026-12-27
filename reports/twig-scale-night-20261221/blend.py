"""Causal reintroduction of graph rotation on sustained turns, before the velocity window."""
from yaw import *
from collections import deque
folder_out=Path('blend');folder_out.mkdir(exist_ok=True)
class Blend:
    def __init__(self,threshold,weight,limit,usegyro):
        self.threshold=np.deg2rad(threshold);self.weight=weight;self.limit=limit
        self.usegyro=usegyro;self.prev=None;self.correction=np.zeros(3)
        self.diff=self.rate=self.offset=0.
        self.trace=[]
    def step(self,pose,native,gyro,impulse):
        t=pose[0];r=R.from_quat(pose[4:])
        ref=R.from_quat(gyro[:4] if self.usegyro else native[4:])
        if self.prev is None:
            self.pos=pose[1:4].copy()
        else:
            t0,p0,last,prior,valid=self.prev
            dt=t-t0
            mag=np.linalg.norm(impulse);weight=0.
            if dt>=1. or mag<1.e-6 or not (gyro[4] and valid):
                self.diff=self.rate=0.
            else:
                up=impulse/mag
                error=last*prior.inv()*ref*r.inv()
                beta=np.exp(-dt)
                self.diff=beta*self.diff+(1.-beta)*(error.as_rotvec()@up)/dt
                self.rate=beta*self.rate+(1.-beta)*((r*last.inv()).as_rotvec()@up)/dt
                weight=self.weight*self.rate**4/(self.rate**4+self.threshold**4)
                lim=self.limit*abs(self.rate)
                gain=lim/np.hypot(self.diff,lim) if self.limit and lim>0 else 1.
                self.offset+=dt*weight*self.diff*gain
                self.offset=np.clip(self.offset,-.05,.05)
                self.correction=self.offset*up
            self.pos+=R.from_rotvec(self.correction).apply(pose[1:4]-p0)
            self.trace.append([t,self.rate,self.diff,weight,self.offset])
        self.prev=t,pose[1:4].copy(),r,ref,gyro[4]
        return np.r_[t,self.pos,(R.from_rotvec(self.correction)*r).as_quat()]
def trial(a,params,targets):
    w=vw.VelocityWindow(a['stamps'],a['acc'],observer=True)
    b=Blend(*params);rows=[]
    if targets is not None:w.enable_acceleration_gate(.005)
    for i,(p,raw,g) in enumerate(zip(a['post'],a['native'],a['gyro'])):
        u=b.step(p,raw,g,w.impulse)
        j=(i-1)//2
        C=a['cov'][j] if i else None
        if C is not None and np.isnan(C).all():C=None
        if targets is not None and i:w.stereo_cue=targets[j]
        rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
    return e.publish(a,np.array(rows)),np.array(b.trace)
modes={'reference':(10.,0.,.005,False),'half':(10.,.5,.005,False),'open':(10.,.5,0.,False),'early':(5.,.5,.005,False),'late':(20.,.5,.005,False),'small':(10.,.25,.005,False),'gyro':(10.,.5,.005,True)}
def study(n):
    a=load(n);ref=a['live'];obs=None
    if n in cams:
        data=np.load('paths/'+n+'-release-extended20.npz');ref=data['p'];obs=data['targets']
    base=e.score(a,ref)['ape'];rows=[]
    for tag,params in modes.items():
        p,u=trial(a,params,obs)
        if tag=='reference':e.validate(p,ref)
        r=e.score(a,p)
        np.savez_compressed(folder_out/(n+'-'+tag+'.npz'),p=p,trace=u)
        rows.append(dict(route=n,model=tag,**r,pct=100*(r['ape']/base-1),peak_deg=np.rad2deg(max(abs(u[:,-1]))),final_deg=np.rad2deg(u[-1,-1])))
    save(str(folder_out/(n+'.csv')),rows)
    print(time.strftime('%H:%M:%S'),n,[round(float(r['ape']),4) for r in rows],flush=True)
    return rows
if __name__=='__main__':save('blend-results.csv',sum(map(study,('sand','ponds','city','m3ed','summer','winter','rosario','park','garden','grass1','grass2','rough')),[]))
