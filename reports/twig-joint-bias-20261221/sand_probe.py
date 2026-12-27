"""Sand only. Diagnose the course correction at the output of the SAME replay."""
from oracle import *
from scipy.spatial.transform import Slerp
from reference import pairs
class Direct(Probe):
    def __init__(self,ref,tag,inc):
        super().__init__(ref,tag,inc)
        self.tag=tag;self.gt=ref['gt'];self.gtrot=Slerp(self.gt[:,0],R.from_quat(self.gt[:,4:8]))
        self.prev=None
    def advance(self,pose,valid,impulse):
        self.pending.popleft()
        t=pose[0];r=R.from_quat(pose[4:])
        if self.prev is None:
            self.pos=pose[1:4].copy()
        else:
            t0,p0,last=self.prev
            if self.tag=='direct_gt' and t0>=self.gt[0,0] and t<=self.gt[-1,0] and np.linalg.norm(impulse)>1.e-6:
                up=impulse/np.linalg.norm(impulse)
                q=self.gtrot([t0,t])
                self.angle+=(last*q[0].inv()*q[1]*r.inv()).as_rotvec()@up
                self.correction=up*self.angle
            self.pos+=R.from_rotvec(self.correction).apply(pose[1:4]-p0)
        self.prev=t,pose[1:4].copy(),r
        return np.r_[t,self.pos,(R.from_rotvec(self.correction)*r).as_quat()]
def one_sand():
    n='sand'
    a,g,t,z=load(n);ref=dict(np.load('inputs/'+n+'-ref.npz'))
    o=dict(np.load('inputs/'+n+'-obs.npz'))
    inc=np.load('result/'+n+'-angles.npz')['base']
    groups=np.split(o['rows'],o['cut'][:-1])
    w=get_weights(t,z)
    rows=[];data={}
    for tag in ('continuous','gt_klt','gt_graph','gt_both','no_turn','direct_gt'):
        cp=inc.copy()
        p=(Direct if tag in ('no_turn','direct_gt') else Probe)(ref,tag,cp)
        if isinstance(p,Direct):cp[:]=np.nan
        # The no-turn/direct variants bypass KLT. trajectory.poses requires consumption.
        if isinstance(p,Direct):
            fn=p.advance
            def wrapped(*args):
                if p.prev is not None:p.turns.popleft()
                return fn(*args)
            p.advance=wrapped
        us,tr=poses(ref,cp,p)
        h=np.array([packet_features(us[2*l:2*l+3],groups[l],o['K'],o['T'],FB[n]) for l in range(len(t)-1)])
        inp=dict(a,poses=us)
        est=np.clip(bank(inp,h,t)[0][:,-2],-.2,.2)
        path=run(inp,t,est,w)
        m=score(ref,path);cnt,v=independent(ref,path)
        assert m['paired']==cnt and abs(m['ape']-v)<1.e-6
        if tag not in ('no_turn','direct_gt'):
            np.testing.assert_allclose(v,float(next(x['ape']for x in read('oracle')if x['route']=='sand'and x['seed']=='421'and x['model']==tag)),atol=1.e-7)
        G,_,up,valid=reference(n,path[:,0])
        ids=np.where(valid)[0];s=ids[0];P=R.from_quat(path[:,4:8])
        err=np.einsum('ij,j->i',(G[s]*P[s].inv()*P*G.inv()).as_rotvec(),up)
        assert np.isfinite(err).all()
        yaw=np.rad2deg(err)
        lo=np.argmin(abs(path[:,0]-67));hi=np.argmin(abs(path[:,0]-87))
        local=(G[lo]*P[lo].inv()*P[hi]*G[hi].inv()).as_rotvec()@up
        rows.append(dict(model=tag,ape=v,yaw_rmse=np.mean(yaw[valid]**2)**.5,turn_err=np.rad2deg(local),added=np.rad2deg(tr[-1]),end=yaw[ids[-1]]))
        data[tag]=yaw;data[tag+'_correction']=np.rad2deg(tr);data['t']=path[:,0];data['edges']=us[:,0];data['valid']=valid
        print(tag,np.round(list(rows[-1].values())[1:],4),flush=True)
    save('sand_probe.csv',rows)
    np.savez_compressed('sand_trace.npz',**data)
if __name__=='__main__':one_sand()
