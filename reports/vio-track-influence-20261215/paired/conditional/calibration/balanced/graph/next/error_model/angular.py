from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
import csv
from score import load,routes,root,delta,pairs
from tools.native_joint.motion_bias import integrate
from tools.native_joint.turn_gain import _fit
here=Path(__file__).parent
def save(path,rows):
 with open(here/path,'w') as f:
    w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)

def direction(x,y,t,left,right):
 def between(v):
    u=t[(t>=v[0])&(t<v[1])]
    z=y[(t>=v[0])&(t<v[1])]
    d=np.sum((u-u.mean())[:,None]*(z-z.mean(0)),axis=0)
    return d/np.linalg.norm(d)
 a,b=between(left),between(right)
 return np.degrees(np.arctan2(np.linalg.norm(np.cross(a,b)),a@b))

def verify_angle(mode):
 n='rosario';a=load(n,mode)
 data={k:np.load(root/(n+'-'+mode+'-'+k+'.npz'))['p'] for k in ('base','combined')}
 if mode=='main':data.update({k:np.load(root/(n+'-'+mode+'-'+k+'.npz'))['p'] for k in ('ray','turn')})
 gt=a['gt']
 j,i=pairs(data['base'][:,0],gt)
 t=data['base'][j,0]-data['base'][0,0]
 pts={k:p[j,1:4]+Rotation.from_quat(p[j,4:]).apply(a['lever']) for k,p in data.items()}
 pts['gt']=gt[i,1:4]
 pts['graph']=a['head'][j,1:4]+Rotation.from_quat(a['head'][j,4:]).apply(a['lever'])
 for left in [(120,140),(125,140),(130,140),(115,140)]:
    for right in [(180,187),(181,187),(180,186)]:
        row={k:direction(None,v,t,left,right) for k,v in pts.items()}
        yield dict(mode=mode,start1=left[0],end1=left[1],start2=right[0],end2=right[1],**row)

def segments(a,step=.5,shift=0.,axis_scale=None,visual_scale=None,offset=0.,interp='hold'):
 x=a['native'];t=x[:,0];T=a['T'][:3,:3]
 start=t.searchsorted(a['stamps'][0]+shift)
 end=t.searchsorted(a['stamps'][-1]+shift,side='right')
 if end<=start:return
 gyro=integrate(t[start:end],a['stamps']+shift,a['rates'],interpolation=interp)
 r=Rotation.from_quat(x[:,4:])
 i=start
 for j in range(start+1,end):
    dt=t[j]-t[i]
    if dt<step:continue
    if np.linalg.norm(x[j,1:4]-x[i,1:4])>.15*dt:
        u=(gyro[i-start].inv()*gyro[j-start]).as_rotvec()@T/dt
        v=(r[i].inv()*r[j]).as_rotvec()@T/dt
        if axis_scale is not None:u*=axis_scale
        if visual_scale is not None:v*=visual_scale
        u[1]+=offset
        yield j, t[j]-t[0], u, v
    i=j

def fit_segment(a,**kw):
 j,t,u,v=map(np.asarray,zip(*segments(a,**kw)))
 for end,count in a['edges'][24::10]:
    idx=np.searchsorted(j,end,side='right')
    if idx<10:continue
    kx,sx=_fit(u[:idx,0],v[:idx,0]-u[:idx,0])
    ky,sy=_fit(u[:idx,1],v[:idx,1]-u[:idx,1])
    yield a['native'][end,0]-a['native'][0,0],idx,kx,sx,ky,sy
def timelines():
 rows=[]
 for n in routes:
    a=load(n,'main')
    h=np.load(root/(n+'-main-combined.npz'))['h']
    vals=np.array(list(fit_segment(a)))
    np.testing.assert_allclose(vals,h[:,:6],atol=1.e-7)
    for lag in (-.02,-.01,-.005,0.,.005,.01,.02):
        l=np.array(list(fit_segment(a,shift=lag)))
        rows.append(dict(ds=n,lag_s=lag,ky_first=l[0,4],ky_final=l[-1,4],kx_final=l[-1,2]))
    print(n,'range',np.round(np.array([r['ky_final'] for r in rows[-7:]])*100,2))
 save('timing.csv',rows)
if __name__=='__main__':
 rows=[r for m in ['main','wide'] for r in verify_angle(m)]
 save('direction.csv',rows)
 print(rows[0]);print({k:np.round([min(r[k] for r in rows),max(r[k] for r in rows)],2) for k in ['gt','combined','graph','base']})
 timelines()
