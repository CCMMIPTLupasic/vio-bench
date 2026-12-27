"""Replay paired_turn with mandatory inertial support using the same fitted inputs."""
from paired_turn import *
from tools.native_joint import metric_stereo as ms
import csv
dst=Path('gated_turn');dst.mkdir(exist_ok=True)
def require(power):
    def support(safe,relaxed,bias,threshold,require_motion=False):
        if not np.isfinite(bias) or bias*relaxed<=0.:return 0.
        return relaxed*bias**power/(bias**power+threshold**power)
    return support
def signals(n,a,D,obs):
    guard=StereoGuard(cams[n][0]);guard.turns=TurnConsensus().turns
    targets=[];directions=[]
    for j in range(len(a['pre'])//2):
        targets.append(guard.update(obs[j],D['t'][2*j:2*j+3],D['stamps'],D['rates'],D['T'],D['K']))
        directions.extend(guard.turns)
    return targets,directions
def window(a,targets,directions):
    w=VelocityWindow(a['stamps'],a['acc'],observer=True)
    turn=TurnConsensus();turn.turns.extend(directions);tilt=GyroTilt(speed_mps=3.)
    w.enable_acceleration_gate(.005)
    rows=[]
    for i,(before,raw,g) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
        turn.push(raw);j=(i-1)//2
        if i%2==1:w.stereo_cue=targets[j]
        C=a['cov'][j] if i else None
        if C is not None and np.isnan(C).all():C=None
        v=tilt.advance(before,g[:4],bool(g[4]),w.impulse)
        u=turn.advance(v,bool(g[4]),w.impulse)
        rows.extend(w.advance(u,g[:4],bool(g[4]),a['log'][j,1] if i else 1.,C))
    assert not turn.turns
    return e.publish(a,np.array(rows))
def suite(n):
    rows=[];a=load(n);D,obs=read(n)
    for r in csv.DictReader(open('paired-turn.csv')):
        if r['route']!=n:continue
        kind=r['kind'];sign=int(r['sign']);path=dst/f'{n}_{kind}_{sign}.json'
        if not path.exists():
            targets,directions=signals(n,a,D,disturb(n,D,obs,kind,sign))
            records=[]
            for power in (0,2,4):
                with patch.object(ms,'supported',require(power) if power else ms.supported):
                    p=window(a,targets,directions)
                val=e.score(a,p)['ape']
                if power==0:assert abs(val-float(r['turn']))<1e-7
                if kind=='clean':np.savez_compressed(dst/f'{n}-{power}.npz',p=p)
                records.append(dict(route=n,kind=kind,sign=sign,power=power,observer=float(r['base']),ape=val,delta=100*(val/float(r['base'])-1)))
            path.write_text(json.dumps(records,allow_nan=False))
            print(time.strftime('%H:%M:%S'),n,kind,sign,np.round([x['ape'] for x in records],4),flush=True)
        rows.extend(json.loads(path.read_text()))
    return rows
if __name__=='__main__':save('gated-turn.csv',sum(map(suite,('m3ed','sand','ponds','city','summer','winter','rosario')),[]))
