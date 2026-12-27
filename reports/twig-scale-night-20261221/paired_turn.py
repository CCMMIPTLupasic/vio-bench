"""One common KLT perturbation to both stereo-scale and heading observers."""
from validate_candidate import *
from tools.native_joint.metric_stereo import camera_rotation
from tools.native_joint.turn_consensus import TurnConsensus
destination=Path('paired_turn');destination.mkdir(exist_ok=True)
def disturb(n,D,obs,kind,sign):
    if kind=='clean':return obs
    K=D['K'];T=D['T'];f=np.diag(K)[:2];c=K[:2,2]
    rng=np.random.default_rng(10810+list(cams).index(n)*10+sign)
    out=[]
    for j,L in enumerate(obs):
        v=L.copy()
        if kind=='depth':v[:,6]+=sign*.5/cams[n][0]
        if kind=='noise':
            v=v[rng.random(len(v))>=.2];v[:,4:6]+=rng.normal(0,.25,(len(v),2))
        if kind in ('half','radial') and .25<=j/len(obs)<.75:
            delta=v[:,2:4]-c
            w=sign*(v[:,1]-v[:,0])*(delta[:,0]>0)
            if kind=='half':v[:,4]+=w
            else:v[:,4:6]+=w[:,None]*delta/np.maximum(np.linalg.norm(delta,axis=1)[:,None],1.)
        if kind in ('yaw05','yaw10'):
            for i in (0,1):
                k=2*j+i
                r=camera_rotation(D['t'][k],D['t'][k+1],D['stamps'],D['rates'],T)
                if r is None:continue
                dt=Rotation.from_matrix(r).as_rotvec()[1]*sign*(.005 if kind=='yaw05' else .01)
                for x,y,q in [(i,i+1,dt),(i+1,i,-dt)]:
                    mask=(v[:,0]==x)&(v[:,1]==y);z=(v[mask,4:6]-c)/f
                    if not len(z):continue
                    xyz=Rotation.from_rotvec([0.,q,0.]).apply(np.c_[z,np.ones(len(z))])
                    v[mask,4:6]=c+f*xyz[:,:2]/xyz[:,2:]
        out.append(v[v[:,6]>1.e-6])
    return out
def run_pair(a,n,D,obs):
    guard=StereoGuard(cams[n][0]);turn=TurnConsensus();guard.turns=turn.turns
    windows=[VelocityWindow(a['stamps'],a['acc'],observer=True) for _ in range(2)]
    tilts=[GyroTilt(speed_mps=3.) for _ in range(2)];rows=[[],[]]
    for w in windows:w.enable_acceleration_gate(.005)
    for i,(before,raw,g) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
        turn.push(raw);j=(i-1)//2
        if i%2==1:
            uv=guard.update(obs[j],D['t'][i-1:i+2],D['stamps'],D['rates'],D['T'],D['K'])
            for w in windows:w.stereo_cue=uv
        C=a['cov'][j] if i else None
        if C is not None and np.isnan(C).all():C=None
        for side,(w,tilt) in enumerate(zip(windows,tilts)):
            v=tilt.advance(before,g[:4],bool(g[4]),w.impulse)
            if side:v=turn.advance(v,bool(g[4]),w.impulse)
            rows[side].extend(w.advance(v,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
    return [e.publish(a,np.array(y)) for y in rows]
def evaluate(n):
    rows=[];a=load(n);D,obs=read(n)
    base=e.score(a,a['live'])['ape']
    for kind,sign in [('clean',0)]+[(tag,s) for tag in ('depth','noise','half','radial','yaw05','yaw10') for s in (-1,1)]:
        path=destination/f'{n}_{kind}_{sign}.json'
        if not path.exists():
            guard,p=run_pair(a,n,D,disturb(n,D,obs,kind,sign))
            if kind=='clean':
                e.validate(guard,np.load('paths/'+n+'-release-extended20.npz')['p'])
                e.validate(p,np.load('paths/'+n+'-candidate.npz')['p'])
            u,v=[e.score(a,q)['ape'] for q in (guard,p)]
            record=dict(route=n,kind=kind,sign=sign,base=base,guard=u,turn=v,turn_pct=100*(v/u-1),total_pct=100*(v/base-1))
            path.write_text(json.dumps(record,allow_nan=False))
            print(time.strftime('%H:%M:%S'),n,kind,sign,np.round([u,v,record['turn_pct']],4),flush=True)
        rows.append(json.loads(path.read_text()))
    return rows
if __name__=='__main__':save('paired-turn.csv',sum(map(evaluate,('sand','ponds','city','m3ed','summer','winter','rosario')),[]))
