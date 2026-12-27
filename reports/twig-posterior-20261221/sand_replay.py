"""Sand, 66.96 to 87 s. Offline diagnostics of short KLT matches, before the turn guard."""
import csv
import numpy as np
from scipy.spatial.transform import Rotation as R,Slerp
from sand.fit import fit,camera_rotation
D=np.load('sand/sand-obs.npz')
a=np.load('sand/original.npz')
cache=np.load('sand/sand.npz')
t=a['native'][:,0]
i0,i1=[np.argmin(abs(t-u)) for u in (67,87)]
ref=a['gt']
interp=Slerp(ref[:,0],R.from_quat(ref[:,4:]))
st=a['stamps']; keep=(st>=t[t>=ref[0,0]][0])&(st<=t[-1])
up=interp(st[keep]).apply(a['acc'][keep]).mean(0);up/=np.linalg.norm(up)
g=interp(t[i0:i1+1]);n=i1-i0
def drift(r):
    delta=g[-1].inv()*g[0]*r[0].inv()*r[-1]
    q=delta.as_quat()
    return (np.rad2deg(2*np.arctan2(g[-1].inv().apply(up)@q[:3],q[3]))+180)%360-180
def compare(name,r):
    r=r[i0:i1+1]
    d=(g[:-1]*r[:-1].inv()*r[1:]*g[1:].inv()).as_rotvec()@up
    print(name,round(drift(r),5),'deg, largest single step error',round(np.rad2deg(abs(d).max()),5))
print('GT deg',np.rad2deg((g[1:]*g[:-1].inv()).as_rotvec()@up).sum())
for name in ['native','head','pre','post','live']:compare(name,R.from_quat(a[name][:,4:]))
compare('gyro (bias adjusted)',R.from_quat(a['gyro'][:,:4]))
for m in ('strict','auto'):compare(m,R.from_quat(np.load('paths/sand-'+m+'.npz')['p'][:,4:]))
obs=np.split(D['rows'].astype(float),D['cut'][:-1])
K,T=D['K'],D['T'];C=R.from_matrix(T[:3,:3])
rates=D['rates'];stamps=D['stamps']
def solve(v,U,forward):
    op=fit(v[:,2:4],v[:,4:6],v[:,6]*63.45581447888104,K,U)
    if op is None:return
    est=R.from_rotvec(op)*R.from_matrix(U)
    return C*(est.inv() if forward else est)*C.inv()
def fused(x,y):
    if x is None or y is None:return
    return x*R.from_rotvec(.5*(x.inv()*y).as_rotvec())
def yaw(k,r):
    return np.rad2deg((g[k-i0]*r*g[k-i0+1].inv()).as_rotvec()@up)

trim=[]
for k in range(i0,i1):
    U=camera_rotation(t[k],t[k+1],stamps,rates,T)
    j=k%2;L=obs[k//2]
    pts=[L[(L[:,0]==i)&(L[:,1]==b)] for i,b in ((j,j+1),(j+1,j))]
    def run(v):return fused(solve(v[0],U,True),solve(v[1],U.T,False))
    pair=run(pts)
    assert bool(cache['valid'][k])==(pair is not None)
    if pair is not None:assert (pair.inv()*R.from_rotvec(cache['increments'][k])).magnitude()<1.e-7


    vs=[]
    for v in pts:
        mag=np.linalg.norm(v[:,4:6]-v[:,2:4],axis=1)
        vs.append(v[np.sort(mag.argsort()[:len(v)-int(np.ceil(len(v)*.25))])])
    trim.append(run(vs))
from native.gyro_tilt import GyroTilt
from native.turn_consensus import TurnConsensus
from native.velocity_window import VelocityWindow
from reference import publish,score,validate
from experiment import run
from split import get_weights
from unittest.mock import patch
inp=dict(np.load('data/sand.npz'))
weights=get_weights(t[::2],np.load('features/sand.npz')['z'])
target=np.load('paths/sand-auto.npz')['target']
def replay(mode):
    directions=[R.from_rotvec(x) if ok else None for x,ok in zip(cache['increments'],cache['valid'])]
    if mode=='trim':directions[i0:i1]=trim
    elif mode=='keep':directions[i0:i1]=[v if v is not None else r for v,r in zip(trim,directions[i0:i1])]
    elif mode=='disable':directions[i0:i1]=[None]*n
    w=VelocityWindow(a['stamps'],a['acc'],observer=True)
    turn=TurnConsensus();turn.turns.extend(directions);tilt=GyroTilt(speed_mps=3.)
    w.enable_acceleration_gate(.005);w.require_motion=True
    rows=[]; poses=[]
    original=w.gravity.advance
    def capture(*args):
        p=original(*args);poses.append(p.copy());return p
    with patch.object(w.gravity,'advance',capture):
        for i,(before,raw,gy) in enumerate(zip(a['pre'],a['native'],a['gyro'])):
            turn.push(raw);j=(i-1)//2
            if i%2==1:w.stereo_cue=(0.,inp['s'][j])
            c=a['cov'][j] if i else None
            if c is not None and np.isnan(c).all():c=None
            v=tilt.advance(before,gy[:4],bool(gy[4]),w.impulse)
            u=turn.advance(v,bool(gy[4]),w.impulse)
            rows.extend(w.advance(u,gy[:4],bool(gy[4]),a['log'][j,1] if i else 1.,c))
    assert not turn.turns
    ps=publish(a,np.array(rows))
    pa=run(dict(inp,poses=np.array(poses)),t[::2],target,weights)
    out=[]
    for tag,p in [('strict',ps),('auto',pa)]:
        if mode=='base':validate(p,np.load('paths/sand-'+tag+'.npz')['p'])
        out.append(dict(mode=mode,model=tag,yaw=drift(R.from_quat(p[i0:i1+1,4:])),ape=score(a,p)['ape']))
    print(out)
    return out
rows=sum(map(replay,['base','disable','trim','keep']),[])
with open('sand-replay.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
