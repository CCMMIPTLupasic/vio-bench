import numpy as np
from score import routes,root,load,delta,rms,norm,pairs,align
from full import fit_bias
from scipy.spatial.transform import Rotation
from pathlib import Path
import csv
folder=Path(__file__).parent
def case(n,mode='main'):
 a=load(n,mode)
 for k in ('p','y','h'):a[k]=np.load(root/(n+'-'+mode+'-balanced-tilt.npz'))[k]
 return a
def trajectory(a):
 p=a['p'];j,i=pairs(p[:,0],a['gt'])
 y=a['gt'][i,1:4]; x=p[j,1:4]+Rotation.from_quat(p[j,4:]).apply(a['lever'])
 u,_,v=np.linalg.svd(np.einsum('ij,ik->jk',x-x.mean(0),y-y.mean(0)));u[:,-1]*=np.sign(np.linalg.det(u@v));A=u@v
 t=p[j,0]-p[j[0],0];q=align(x,y);e=q-y
 samples=a['acc'][np.clip(a['stamps'].searchsorted(p[j,0])-1,0,len(a['acc'])-1)]
 up=Rotation.from_quat(p[j,4:]).apply(samples).mean(0)@A;up=up/np.linalg.norm(up)
 return t,q,y,e,up
def diagnose(n):
 a=case(n)
 t,q,y,e,up=trajectory(a)
 z=e@up
 k=t.searchsorted(t+10.);s=np.flatnonzero(k<len(t));s=s[(t[k[s]]-t[s])<10.3]
 diff=e[k[s]]-e[s];gt=y[k[s]]-y[s];mask=norm(gt)>.5
 forward=gt[mask]/norm(gt[mask])[:,None]
 side=np.cross(up,forward);side/=norm(side)[:,None]
 elev=np.cross(forward,side)
 def project(x):return np.sqrt(np.mean(np.sum(diff[mask]*x,axis=1)**2))
 print(n,'ape,vert,flat',*[round(x,3) for x in (rms(e),np.mean(z**2)**.5,rms(e-z[:,None]*up))],'10s long side vert',*[round(project(x),3) for x in (forward,side,elev)])
 t0=a['native'][0,0]
 rates=a['pairs']
 for j,count in a['edges'][24::10]:
    if count<10:continue
    if j<a['edges'][-1,0]-125 and j>a['edges'][24,0]+220:continue
    b=fit_bias(rates[:count,0],rates[:count,1:])
    R=Rotation.from_quat(a['native'][j,4:]);cam=R.apply(-a['T'][:3,1])
    print(' ',round(a['native'][j,0]-t0,1),count,'bias mrad/s',np.round(1000*b,3),'yaw',round(float((R.apply(b)@cam)*1000),3))
 for start in range(0,int(t[-1]),30):
    m=(t>=start)&(t<start+30)
    if m.sum()<5:continue
    d=np.diff(q[m],axis=0);gt=np.diff(y[m],axis=0)
    print(start,*np.round([rms(e[m]),np.linalg.norm(e[m][-1]-e[m][0]),np.linalg.norm(q[m][-1]-q[m][0])-np.linalg.norm(y[m][-1]-y[m][0]),np.ptp(z[m])],3))
if __name__=='__main__':
 for n in routes:diagnose(n)
