"""Use the fitted rotation term of each directed residual as a separate angular cue."""
from blend_safe import *
from addon import stereo_fit
from addon.metric_stereo import camera_rotation
env=dict(np=np)
code=inspect.getsource(stereo_fit.fit).split('    sensitivity =')[0]+'    return p[3:6] / f.mean()\n'
exec(code,env)
fitter=env['fit']
dest=Path('klt_turn');dest.mkdir(exist_ok=True)
def candidate(n,a):
    D,obs=read(n)
    t=a['pre'][:,0];T,K=D['T'],D['K'];C=R.from_matrix(T[:3,:3])
    np.testing.assert_allclose(t,D['t'][:len(t)],rtol=0.,atol=2.e-6)
    fb=cams[n][0]
    arr=np.zeros((len(t)-1,3));valid=np.zeros(len(arr),bool);agreement=np.zeros(len(arr))
    for k in range(len(t)-1):
        rotation=camera_rotation(t[k],t[k+1],D['stamps'],D['rates'],T)
        if rotation is None:continue
        L=obs[k//2];j=k%2
        estimates=[]
        for i,b,U in [(j,j+1,rotation),(j+1,j,rotation.T)]:
            v=L[(L[:,0]==i)&(L[:,1]==b)]
            op=fitter(v[:,2:4],v[:,4:6],v[:,6]*fb,K,U)
            if op is not None:
                est=R.from_rotvec(op)*R.from_matrix(U)
                estimates.append(C*(est.inv() if i==j else est)*C.inv())
        if len(estimates)==2:
            x,y=estimates;diff=(x.inv()*y).as_rotvec()
            arr[k]=(x*R.from_rotvec(.5*diff)).as_rotvec()
            valid[k]=True
            agreement[k]=np.linalg.norm(diff)
    np.savez_compressed(dest/(n+'.npz'),increments=arr,valid=valid,agreement=agreement)
    return R.from_rotvec(arr),valid,agreement
class Third(Robust):
    def __init__(self,*params):
        super().__init__(*params)
        self.confirm=0.;self.rotations=[]
    def step(self,pose,raw,g,impulse):
        z=R.from_quat(pose[4:])
        if self.prev is None:
            self.frame=R.identity();self.index=0
        else:
            t0,p0,last,prior,covered=self.prev
            dt=pose[0]-t0
            rel=last.inv()*z
            if self.ok[self.index]:
                klt=self.candidate[self.index]
                if self.kind=='klt':rel=klt
                elif self.kind=='both':
                    err=(klt*rel.inv()).as_rotvec()
                    graph=(self.old.inv()*R.from_quat(raw[4:])*rel.inv()).as_rotvec()
                    mag=np.linalg.norm(impulse)
                    if mag>1.e-6:
                        up=last.inv().apply(impulse/mag)
                        x,y=err@up,graph@up
                        if x*y>0:
                            rel=R.from_rotvec(up*np.sign(x)*min(abs(x),abs(y)))*rel
            self.frame=self.frame*rel
            self.index+=1
        self.old=R.from_quat(raw[4:])
        native=np.r_[raw[:4],self.frame.as_quat()]
        return super().step(pose,native,g,impulse)
exec(inspect.getsource(trial).replace('def trial(a,params,targets):','def replay_klt(a,b,targets):').replace('b=Blend(*params)','tilt=GyroTilt(speed_mps=3.)').replace("a['post']","a['pre']").replace('u=b.step(p,raw','v=tilt.advance(p,g[:4],bool(g[4]),w.impulse)\n        u=b.step(v,raw'))
def analyze_klt(n):
    rows=[];a=load(n);ref=np.load('paths/'+n+'-release-extended20.npz')
    q,valid,diff=candidate(n,a)
    base=e.score(a,ref['p'])['ape']
    for kind in ('none','klt','both'):
        b=Third(*modes['both'])
        b.candidate,b.ok,b.kind=q,valid,kind
        p,u=replay_klt(a,b,ref['targets'])
        if kind=='none':e.validate(p,ref['p'])
        r=e.score(a,p)
        rows.append(dict(route=n,source=kind,valid=valid.sum(),steps=len(valid),median_deg=np.rad2deg(np.median(diff[valid])) if valid.any() else '',**r,pct=100*(r['ape']/base-1),peak_deg=np.rad2deg(max(abs(u[:,-1]))),final_deg=np.rad2deg(u[-1,-1])))
    print(n,round(valid.mean(),3),np.round([x['ape'] for x in rows],4),flush=True)
    return rows
if __name__=='__main__':save('klt-turn.csv',sum(map(analyze_klt,('sand','ponds','city','m3ed','summer','winter','rosario')),[]))
