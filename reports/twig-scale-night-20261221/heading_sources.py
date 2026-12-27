"""Offline heading drift on fixed bin boundaries. Use common reference frames."""
from attitude import *
from tools.native_joint.motion_bias import integrate
from inputs import read
def compare(n):
    a=load(n);gt=a['gt']
    D,_=read(n)
    t=a['native'][:,0];ix=(t>=gt[0,0])&(t<=gt[-1,0])
    raw=integrate(t,D['stamps'],D['rates'])
    rr=Slerp(gt[:,0],Rotation.from_quat(gt[:,4:8]))
    keep=(a['stamps']>=t[ix][0])&(a['stamps']<=t[ix][-1])
    up=rr(a['stamps'][keep]).apply(a['acc'][keep]).mean(0);up/=np.linalg.norm(up)
    g=rr(t[ix])
    assert np.all(a['gyro'][ix,4])
    stages={k:Rotation.from_quat(a[k][:len(t),4:])[ix] for k in ('head','native','pre','post','live')}
    stages.update(raw=raw[ix],gyro=Rotation.from_quat(a['gyro'][ix,:4]),guard=Rotation.from_quat(np.load(f'paths/{n}-release-extended20.npz')['p'][:len(t),4:])[ix])
    for k in ('head','native','pre','post','live'):np.testing.assert_allclose(a[k][:len(t),0],t,atol=1.e-7,rtol=0.)
    axes=g.inv().apply(up)
    tt=t[ix]-t[0]
    rows=[]
    def drift(rot,s,r):
        delta=g[r].inv()*g[s]*rot[s].inv()*rot[r]
        v=delta.as_quat()
        return np.rad2deg(2*np.arctan2(np.dot(axes[r],v[:3]),v[3]))%360.
    for width in (2,5,10,20,30,60):
        for start in range(0,int(tt[-1])-width+1):
            s,r=[int(np.argmin(abs(tt-x))) for x in (start,start+width)]
            signed=np.rad2deg(np.einsum('ij,j->i',(g[s+1:r+1]*g[s:r].inv()).as_rotvec(),up))
            errors={stage:(drift(rot,s,r)+180)%360-180 for stage,rot in stages.items()}
            rows.append(dict(route=n,start=start,width=width,t0=tt[s],t1=tt[r],signed=signed.sum(),angle=abs(signed).sum(),**errors))
    return rows
if __name__=='__main__':
    rows=[]
    for n in ('sand','ponds','city','m3ed'):
        q=compare(n);rows+=q
        for w in (5,10,20):
            vmax=max([x for x in q if x['width']==w],key=lambda x:abs(x['signed']))
            print(n,{k:round(float(u),3) for k,u in vmax.items() if k!='route'})
    save('heading-sources.csv',rows)
