"""Bound the contribution of the two extra angular channels. No graph/scale recomputation."""
import csv
import turn_stress
from klt_turn import *
from tools.native_joint import metric_stereo as ms
dest=Path('strict_turn');dest.mkdir(exist_ok=True)
def require(safe,relaxed,bias,threshold):
    if not np.isfinite(bias) or bias*relaxed<=0.:return 0.
    return relaxed*bias**4/(bias**4+threshold**4)
ms.supported=require
from scipy.spatial.transform import Rotation as R
# Only substitute the additional native rotation used in the turn estimator.
exec(inspect.getsource(trial).replace('def trial(a,params,targets):','def replay_unstable(a,b,targets,other):').replace('b=Blend(*params)','tilt=GyroTilt(speed_mps=3.)').replace("a['post']","a['pre']").replace("a['native']","other").replace('u=b.step(p,raw','v=tilt.advance(p,g[:4],bool(g[4]),w.impulse)\n        u=b.step(v,raw'))
def distort_klt(a,arr,gain,drift,delay):
    # Apply the same type of observation distortion to the local KLT rotation.
    t=a['pre'][:,0];mat=R.from_rotvec(arr);native=a['native'][:len(t)].copy()
    rot=R.from_quat(native[0,4:]);chain=[rot.as_quat()]
    for m in mat:
        rot=rot*m;chain.append(rot.as_quat())
    native[:,4:]=chain
    alt=turn_stress.variant({**a,'native':native},gain,drift,delay)
    rr=R.from_quat(alt[:,4:])
    return rr[:-1].inv()*rr[1:]
def check(n):
    rows=[];a=load(n);ref=np.load('paths/'+n+'-release-extended20.npz')
    archive=np.load('klt_turn/'+n+'.npz');arr=archive['increments'];valid=archive['valid']
    base=e.score(a,np.load('paths/'+n+'-smooth-motion4.npz')['p'])['ape']
    for typ,gain,drift,delay in turn_stress.tests():
        alt=turn_stress.variant(a,gain,drift,delay)
        klt=distort_klt(a,arr,gain,drift,delay)
        for channel in (('graph',) if typ=='clean' else ('graph','klt','both')):
            b=Third(*modes['both'])
            b.candidate=klt if channel!='graph' else R.from_rotvec(arr)
            b.ok=valid;b.kind='both'
            p,u=replay_unstable(a,b,ref['targets'],alt if channel!='klt' else a['native'])
            r=e.score(a,p)
            if typ=='clean':
                e.validate(p,np.load('paths/'+n+'-strict.npz')['p'])
                np.savez_compressed(dest/(n+'-consensus.npz'),p=p,u=u)
            rows.append(dict(route=n,channel=channel,case=typ,gain=gain,drift=drift,delay=delay,ref=base,ape=r['ape'],pct=100*(r['ape']/base-1),peak_deg=np.rad2deg(max(abs(u[:,-1]))),final_deg=np.rad2deg(u[-1,-1])))
    save(str(dest/(n+'.csv')),rows)
    print(time.strftime('%H:%M:%S'),n,[(tag,np.round(np.percentile([r['pct'] for r in rows if r['channel']==tag],[0,50,100]),2)) for tag in ('graph','klt','both')],flush=True)
    return rows
if __name__=='__main__':save('strict-turn-stress.csv',sum(map(check,('sand','ponds','city','m3ed','summer','winter','rosario')),[]))
