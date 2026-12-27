from diag import *
from tools.native_joint.motion_bias import integrate
def axes(a):
    x=a['native'];t=x[:,0];s=a['stamps']
    r=Rotation.from_quat(x[:,4:])
    idx=t.searchsorted(s[0]);g=integrate(t[idx:],s,a['rates'])
    raw=(g[0].inv()*g).as_quat()
    g=Rotation.from_quat(np.vstack([np.tile(raw[0],(idx,1)),raw]))
    q=a['y'];u=Rotation.from_quat(q[:,4:])
    up=u.apply(a['acc'][np.maximum(0,s.searchsorted(q[:,0])-1)])
    up=up.mean(0);up/=np.linalg.norm(up)
    proj=u.inv().apply(up)
    tc=a['T'][:3,2]
    def angles(rot):
        return np.einsum('ij,ij->i',(rot[:-1].inv()*rot[1:]).as_rotvec(),proj[:len(rot)-1])
    z=angles(r);h=angles(g);w=angles(u)
    d=np.diff(t);v=norm(np.diff(x[:,1:4],axis=0))/d
    return t[:-1]-t[0],d,v,z,h,w
if __name__=='__main__':
 for n in ('rosario','winter','summer','park','m3ed','garden'):
    a=case(n)
    t,d,v,z,h,w=axes(a);t=t[:len(w)];d=d[:len(w)];h=h[:len(w)];z=z[:len(w)]
    print(n,'delta angle native/raw/tilt,turn,b raw-vis mrad/s')
    for start in range(0,int(t[-1]),10 if n in ('rosario','winter') else 30):
        m=(t>=start)&(t<start+(10 if n in ('rosario','winter') else 30))
        print(start,*np.round([*(a[m].sum()*57.3 for a in (z,h,w)),abs(h[m]).sum()*57.3,((h-z)[m].sum()/d[m].sum())*1000],2))
