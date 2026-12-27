"""Diagnostic upper-bound experiment. Uses reference rotation, speed and part of reference target."""
from lateral import *
def avg(x,h,dt):
    if x.ndim==1:return average(x,np.r_[0,np.cumsum(dt)],h)
    return np.column_stack([avg(v,h,dt)for v in x.T])
def calibrate(X,Y):
    mean=np.zeros(X.shape[1]);weights=np.ones(len(Y))
    for _ in range(10):
        mean=np.linalg.lstsq(X*weights[:,None],Y*weights,rcond=1e-6)[0]
        res=Y-np.einsum('ij,j->i',X,mean)
        weights=(1+(res/max(1e-7,robust(res)))**2/4)**(-.25)
    return mean
def test(n):
    v=np.load('lateral/'+n+'.npz');a=data(n)
    t=v['t'];dt=np.diff(t);s=a['stamps'];gt=a['gt']
    tm=.5*(t[1:]+t[:-1]);F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    q=F(tm.clip(gt[0,0],gt[-1,0]));mask=(s>=max(t[0],gt[0,0]))&(s<=min(t[-1],gt[-1,0]))
    st=s[mask]
    f=F(st).apply(a['acc'][mask])
    vel=CubicSpline(gt[:,0],gaussian_filter1d(gt[:,1:4],.20/np.median(np.diff(gt[:,0])),axis=0),axis=0)
    u=unit(np.mean(f,axis=0)-(vel(st[-1],1)-vel(st[0],1))/(st[-1]-st[0]))
    left=unit(np.cross(u,q.apply(a['T'][:3,2])))
    e1=unit(np.cross(u,left[0]));e2=np.cross(u,e1)
    h0=np.column_stack([np.ones(len(tm)),dot(left,e1),dot(left,e2)])
    x=v['ay']-v['model'];z=v['change']-v['model'];y=x-z
    rows=[]
    for h in [8,40,80]:
        k=np.r_[0,np.cumsum(~(v['good']&(v['speed']>=2.)))]
        ok=(k[h:]-k[:-h]==0)
        if ok.sum()<3:continue
        X=avg(h0,h,dt);Y=avg(y,h,dt);V=avg(v['speed'],h,dt)
        slip=avg(z,h,dt)
        acc=avg(x,h,dt)
        # Disjoint 30 s time blocks. Keep a one-second gap between training and test.
        b1=np.floor((t[:-h]-t[0]-0.)/30)
        b2=np.floor((t[h:]-t[0]+1.)/30)
        good=ok&(b1==b2)
        def record(label,m,err):
            speed=V[m];error=err[m]
            eq=np.rad2deg(error/speed)
            rows.append(dict(route=n,steps=h,mode=label,n=len(speed),rmse=rms(error),median=np.median(abs(error)),equiv_dps=rms(eq),versus_002=rms(eq)/.02,max_condition=None))
        record('all_raw',ok,acc);record('slip',ok,slip);record('force',ok,Y)
        p=calibrate(X[ok],Y[ok]);residual=Y-np.einsum('ij,j->i',X,p)
        record('oracle_force',ok,residual);record('oracle_total',ok,residual+slip)
        blocks=np.unique(b1[good]);pred=Y.copy();intercept=Y.copy();ridge=Y.copy();cond=np.zeros(len(Y))
        if len(blocks)<2:continue
        for b in blocks:
            train=good&(b1!=b);test=good&(b1==b)
            p=calibrate(X[train],Y[train])
            pred[test]-=np.einsum('ij,j->i',X[test],p)
            intercept[test]-=np.median(Y[train])
            # Independent-block approximation and a physical prior, 0.15 m/s² and 1 degree.
            A=X[train];noise=(.12/np.sqrt(h*np.median(dt)))**2*h
            normal=np.einsum('ij,ik->jk',A,A)+np.diag(noise/np.array([.15,np.deg2rad(1)*9.81,np.deg2rad(1)*9.81])**2)
            coef=np.linalg.solve(normal,np.einsum('ij,i->j',A,Y[train]))
            ridge[test]-=np.einsum('ij,j->i',X[test],coef)
            cond[test]=np.linalg.cond(A)
        for tag,e in [('test_raw',acc),('test_force',Y),('test_intercept',intercept),('test_corrected',pred),('test_residual',pred+slip),('ridge',ridge),('ridge_total',ridge+slip)]:
            record(tag,good,e)
            rows[-1]["max_condition"]=np.max(cond)
    return rows
if __name__=='__main__':save('lateral_parts.csv',sum(map(test,FOUR),[]))
