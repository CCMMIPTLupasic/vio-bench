"""Offline change of two published camera increments using gyro and a frame-wide error."""
from audit import read,d,measure,write
from direction import estimate
from labels import fresh,groups
from likelihood import margin
from rays import rotations,ray_error
from tools.track_influence.common_mode import rotate_pair
from scipy.spatial.transform import Rotation
from scipy.spatial.distance import cdist
import numpy as np
import sys

def compute(name,c):
 if name=='m3ed':
    a,_,clock=fresh()
    z=np.load(d/'m3ed-imu.npz')
 else:
    data=np.load(d/(name+'-fresh.npz'))
    a,clock=data['rows'].astype(float),data['clock']
    z=np.load(d/(name+'.npz'))
 K,T=z['K'],z['T']
 G,gaps=rotations(clock,K,T,z['stamps'],z['rates'])
 x=np.c_[np.ones(len(a)),np.log(a[:,1]-a[:,0]),np.log1p(100*(1-a[:,7])),np.log1p(np.linalg.norm(a[:,5:7]-a[:,3:5],axis=1))]
 sd=np.exp(np.einsum('ij,j->i',x,c))
 entries={1:[],3:[],5:[]}
 for idx in groups(a):
    s,k=a[idx[0],:2].astype(int)
    age=k-s
    if age not in entries or len(idx)<30 or gaps[k]!=gaps[s]:continue
    X=a[idx,3:5];Y=a[idx,5:7]
    R=G[k].T@G[s]
    init=ray_error(X,Y,a[idx,7],K,R)[2]
    dist=cdist(X,X)
    rho=.78*(np.exp(-.5*(dist/40.)**2).sum()-len(idx))/(len(idx)*(len(idx)-1))
    v={'standard':init}
    for key in ('common','diagonal'):
        v[key]=estimate(X,Y,K,R,init,sd[idx],rho,key)
    v['half']=v['common']
    entries[age].append((s,k,v))
 return entries,clock,T

def correct(p,key,age,entries,clock,T):
 R=Rotation.from_quat(p[:,4:8])
 offset=len(clock)-len(p)
 np.testing.assert_allclose(clock[offset:],p[:,0],rtol=0,atol=2.e-6)
 arm=R.apply(T[:3,3])
 ctr=p[:,1:4]+arm
 steps=np.diff(ctr,axis=0)
 y=steps.copy()
 active=considered=0
 prev=-1
 for s,k,v in entries[age]:
    end=k-offset;start=s-offset
    if start<0 or end<2:continue
    assert end-2>=prev
    prev=end
    considered+=1
    direction=R[end].apply(T[:3,:3]@v[key])
    y[end-2:end],used=rotate_pair(steps[end-2:end],ctr[end]-ctr[start],direction,fraction=.5 if key=='half' else 1.)
    active+=int(used)
 np.testing.assert_allclose(np.linalg.norm(y,axis=1),np.linalg.norm(steps,axis=1),atol=1.e-10)
 out=p.copy()
 out[1:,1:4]=ctr[0]+np.cumsum(y,axis=0)-arm[1:]
 return out,active,considered

def run(name):
 rows,_,data,_=read(d/name,True)
 results=[]
 z=np.load(d/'labelled.npz')
 _,coef=margin(z['rows'].astype(float),z['signed'],z['rows'][:,1]<=500)
 for ds in ('m3ed','sand','ponds'):
    details=compute(ds,coef)
    for route in [ds,ds+'Cal']:
        for source in ['balanced','dualGuard']:
            if (route,source,'p') not in data:continue
            p=data[route,source,'p']
            gt,lever=[data[route,'ref',k] for k in ('gt','lever')]
            base=measure(p,gt,lever)
            for age in [3,1,5]:
                for variant in ['standard','diagonal','common','half']:
                    out,n,m=correct(p,variant,age,*details)
                    stats=measure(out,gt,lever)
                    results.append(dict(ds=route,source=source,age=age,variant=variant,eligible=m,active=n,before_m=base['ape_m'],ape_m=stats['ape_m'],gain_pct=100*(1-stats['ape_m']/base['ape_m']),before_mm=base['mean_2s']*1000,mean_mm=stats['mean_2s']*1000))
                    if age==3 and variant=='common':print(route,source,n,round(base['ape_m'],4),round(stats['ape_m'],4))
 write('replay.csv',results)
if __name__=='__main__':run(sys.argv[1])
