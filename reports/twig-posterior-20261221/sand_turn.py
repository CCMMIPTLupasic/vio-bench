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
out=[];raw=[];series={k:[] for k in ('KLT','longest','top10','top25')}
for k in range(i0,i1):
    U=camera_rotation(t[k],t[k+1],stamps,rates,T)
    fallback=C*R.from_matrix(U).inv()*C.inv()
    raw.append(fallback)
    j=k%2;L=obs[k//2]
    pts=[L[(L[:,0]==i)&(L[:,1]==b)] for i,b in ((j,j+1),(j+1,j))]
    def run(v):return fused(solve(v[0],U,True),solve(v[1],U.T,False))
    pair=run(pts)
    assert bool(cache['valid'][k])==(pair is not None)
    if pair is not None:assert (pair.inv()*R.from_rotvec(cache['increments'][k])).magnitude()<1.e-7
    row=dict(t=t[k],n_f=len(pts[0]),n_b=len(pts[1]),raw=yaw(k,fallback),valid=int(pair is not None))
    order=[np.linalg.norm(v[:,4:6]-v[:,2:4],axis=1).argsort() for v in pts]
    for tag,frac in zip(series,(0,None,.10,.25)):
        est=pair if frac==0 else run([v[np.sort(o[:-(1 if frac is None else int(np.ceil(frac*len(o))))])] for v,o in zip(pts,order)])
        row[tag]=yaw(k,est) if est is not None else ''
        series[tag].append(est if est is not None else fallback)
    changes=[];loss=0
    if pair is not None:
        est=[solve(pts[0],U,True),solve(pts[1],U.T,False)]
        for idx,v in enumerate(pts):
            for l in range(len(v)):
                u=est.copy();u[idx]=solve(np.delete(v,l,axis=0),U.T if idx else U,idx==0)
                trial=fused(*u)
                if trial is None:loss+=1
                changes.append(abs(yaw(k,trial if trial is not None else fallback)-row['KLT']))
    row.update(deletions=len(changes),loss=loss,peak=max(changes,default=0))
    out.append(row)
def total(rot):
    p=R.identity()
    for r in rot:p=p*r
    return drift(R.from_quat([R.identity().as_quat(),p.as_quat()]))
print('raw',total(raw))
for tag,rot in series.items():
    sel=[x for x in out if x['valid'] and x[tag]!='']
    print(tag,'drift using raw gyro fallback',total(rot),'usable',sum(x[tag]!='' for x in out),'common',len(sel),'sum on common steps (baseline vs variant)',sum(x['KLT'] for x in sel),sum(x[tag] for x in sel))
print('deletions',sum(x['deletions'] for x in out),'lost pairs',sum(x['loss'] for x in out),'largest change',max(out,key=lambda x:x['peak']))
with open('sand-turn.csv','w') as f:
    w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
