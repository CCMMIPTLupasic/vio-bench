"""Numerical, analytic and causal tests independent of all reference poses."""
from joint_window import *
def kalman_ref(r,opts):
    p=np.diag([100.]*3+[4.]*3)
    y=[]
    for i,row in enumerate(r):
        dt=row[0];d=row[1:4];F=row[4:7];J=row[7:10]
        if i==0:x=np.r_[d-J+.5*F,F/dt]
        H=np.column_stack([np.eye(3),-.5*dt*np.eye(3),-d])
        V=np.zeros((7,7));V[:6,:6]=p;V[-1,-1]=opts['sigma']**2
        R=opts['sv']**2*np.eye(3)
        m=np.r_[x,0.]
        # Solve full posterior, including the scale variable.
        prec=np.linalg.inv(V)+mm(mm(H.T,np.linalg.inv(R)),H)
        rhs=vecmul(np.linalg.inv(V),m)+vecmul(H.T,(d-J)/opts['sv']**2)
        mean=np.linalg.solve(prec,rhs)
        P=np.linalg.inv(prec)[:6,:6]
        y.append(np.r_[mean[-1],mean[:3]-.5*dt*mean[3:6]+J,mean[3:6],np.diag(P)[3:]])
        A=np.eye(6);A[:3,3:]=-dt*np.eye(3)
        x=vecmul(A,mean[:6])+np.r_[F,np.zeros(3)]
        sg,sa=opts['sg'],opts['sa']
        p=mm(mm(A,P),A.T)+np.kron(np.array([[sa**2*dt+sg**2*dt**3/3.,-.5*sg**2*dt**2],[-.5*sg**2*dt**2,sg**2*dt]]),np.eye(3))
    return np.array(y)
def trim(a,k):
    b={key:a[key][:2*k+1] for key in ['pre','post','tilt','gyro','y']}
    b.update({key:a[key][:k] for key in ['cov','visual','log']})
    b['T']=a['T'];b['K']=a['K']
    m=a['stamps'].searchsorted(b['y'][-1,0],'right')
    b.update(stamps=a['stamps'][:m],acc=a['acc'][:m])
    assert 'gt' not in b
    return b
def predict(a,c=Options()):
    y=combined(a,metric=None)
    o=observations(a,y);z=solve_all(a,o,c,check=True)
    return apply(y,z)
def test():
    opts=dict(sv=.04,sa=.1,sg=.15,sigma=.03,robust=0.)
    for n in routes:
        a=load(n);r=data(a)
        rr=r[r[:,14]>0][:180]
        np.testing.assert_allclose(fit(rr,**opts)[:,:10],kalman_ref(rr,opts),rtol=1.e-6,atol=1.e-8)
        y=predict(a);p=publish(a,y)
        for k in [3,20,130,len(r)//2,len(r)-9]:
            b=trim(a,k);yp=predict(b)
            np.testing.assert_allclose(yp,y[:len(yp)],atol=1.e-8,rtol=0.)
            mask=(a['at']<=yp[-1,0])|~np.isfinite(a['at'])
            b.update(at=a['at'][mask],head=a['head'][mask],native=a['native'][:len(yp)])
            np.testing.assert_allclose(publish(b,yp),p[mask],atol=1.e-8,rtol=0.)
        print(n,'checked',flush=True)
if __name__=='__main__':test()
