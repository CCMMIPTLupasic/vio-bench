from online_adapter import AlignedIMU
from reproduce import *
from scipy.spatial.transform import Rotation as R
from clock_model import prefix,at
from signals import save

def one(n):
    a=observations(n) if n!='sand2'else dict(np.load('held/sand2-data.npz'))
    s=a['stamps'];w=a['rates'];f=a['acc'];t=a['t']
    vis=np.load('optical/'+n+'.npz')['pnp'][:,:3]
    b=AlignedIMU()
    d=delay(t,s,w,vis)[:,0]
    st,W,F=retime(t,s,w,f,d)
    u=at(t,st,W,prefix(st,W));target=u[:-1].inv()*u[1:]
    def integ(x):
        j=st.searchsorted(x,side='right')-1
        return imp[j]+F[j]*(x-st[j])[:,None]
    imp=np.vstack([np.zeros((1,3)),np.cumsum(np.diff(st)[:,None]*F[:-1],axis=0)])
    force=np.diff(integ(t),axis=0)
    errors=[]
    for i,(l,r)in enumerate(zip(t[:-1],t[1:])):
        k=max(0,s.searchsorted(l-.016,'right')-1);m=s.searchsorted(r+.016)+1
        try:v=b.begin(l,r,s[k:m],w[k:m],f[k:m])
        except BufferError:
            assert not (s[0]<=l-.016 and s[-1]>=r+.016);continue
        rel=prefix(v.edges,np.vstack([v.gyro,v.gyro[-1]]))[-1]
        delta=np.diff(v.edges)@v.acc
        b.finish(vis[i])
        errors.append([abs(v.shift-d[i]),(rel.inv()*target[i]).magnitude(),np.linalg.norm(delta-force[i])])
    x,y,z=np.max(errors,axis=0)
    print(n,len(errors),np.array([x,y,z]),flush=True)
    assert x<1.e-8 and y<1.e-7 and z<1.e-7
    return dict(route=n,steps=len(t)-1,covered=len(errors),clock_s=x,rot_rad=y,force_ms=z)
if __name__=='__main__':save('adapter.csv',[one(n)for n in FOUR+SPOT+NEW])
