from horizon import *
from tools.native_joint.tilt_reference import _impulse,_norm,_unit
def prep(a,poses):
 t=poses[:,0];s=a['stamps']
 p=poses[:,1:4];r=Rotation.from_quat(poses[:,4:8])
 f=max(0,s.searchsorted(t[0],side='right')-1)
 e=s.searchsorted(t[-1],side='right')
 s=s[f:e];force=a['acc'][f:e]
 left=np.clip(t.searchsorted(s,side='right')-1,0,len(t)-2)
 alpha=np.clip((s-t[left])/(t[left+1]-t[left]),0,1)
 dr=(r[:-1].inv()*r[1:]).as_rotvec()
 y=(r[left]*Rotation.from_rotvec(dr[left]*alpha[:,None])).apply(force)
 dt=np.diff(np.r_[s,t[-1]])[:,None]
 I=np.vstack([np.zeros(3),np.cumsum(y*dt,axis=0)])
 J=np.vstack([np.zeros(3),np.cumsum((I[:-1]+.5*y*dt)*dt,axis=0)])
 b=np.maximum(0,s.searchsorted(t,side='right')-1)
 h=np.maximum(0,t-s[b])[:,None]
 return I[b]+h*y[b],J[b]+h*(I[b]+.5*h*y[b])

def rotation(a,raw,pre,exact=True,chord=.5,span=5.,speed=3.,charge=1.,start=None):
 I,J=pre;t=raw[:,0];p=raw[:,1:4]
 b=np.maximum(0,np.minimum(np.arange(len(t))-1,t.searchsorted(t-chord)))
 dt=np.maximum(.001,t-t[b])[:,None]
 F=(J-J[b])/dt if exact else .5*(I+I[b])
 c=F-(p-p[b])/dt
 i=t.searchsorted(t-span)
 duration=t-t[i]
 g=c-c[i];mag=_norm(g)[:,0]/np.maximum(.001,duration)
 ok=(duration>=span-.3)&(b[i]>0)&(t[b[i]]>=a['stamps'][0])&(mag>6)&(mag<14)
 u=_unit(g)
 W=ok*1.
 if start is not None:W*=np.exp(-(t-t[0])/start)
 u0=_unit(np.cumsum(u*W[:,None],axis=0))
 rv=np.cross(u,u0)
 rv*=np.minimum(.05/np.maximum(_norm(rv),1.e-9),1.)
 travel=np.r_[0.,np.cumsum(_norm(np.diff(p,axis=0))[:,0])]
 v=(travel-travel[i])/np.maximum(.001,duration)
 weight=ok/(1+(v/speed)**4)
 return rv*(weight*charge)[:,None]

def apply(x,rot):
 out=x.copy()
 out[1:,1:4]=x[0,1:4]+np.cumsum(Rotation.from_rotvec(.5*(rot[1:]+rot[:-1])).apply(np.diff(x[:,1:4],axis=0)),axis=0)
 out[:,4:]=(Rotation.from_rotvec(rot)*Rotation.from_quat(x[:,4:])).as_quat()
 return out

def evaluate(n):
 a=data(n);z=np.load(n+'.npz');raw=z['raw']
 pre=prep(a,raw);p=emit(a,apply(raw,rotation(a,raw,pre,exact=False)))
 np.testing.assert_allclose(p[:,:4],z['p'][:,:4],atol=1.e-7)
 tests=dict(base={'exact':False},integral={})
 for key,vs in [('chord',[.25,1.,2.]),('charge',[.7,1.3,1.6]),('speed',[1.5,4.,6.,20.]),('span',[2.,3.,7.,10.]),('start',[5.,15.,30.])]:
    for v in vs:tests[key+str(v)]={key:v}
 for label,kw in tests.items():
    q=apply(raw,rotation(a,raw,pre,**kw))
    yield label,metric(a,emit(a,q))
if __name__=='__main__':
 tests=[dict(evaluate(n)) for n in DS]
 for label in tests[0]:print(label,*[round(d[label],4) for d in tests])
