"""Diagnostic tests of the lateral acceleration relation. Never a source of production poses."""
from signals import *
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
def rms(x):return np.mean(x*x)**.5
def robust(x):return 1.4826*np.median(abs(x-np.median(x)))
def average(x,t,h):
    dt=np.diff(t)
    C=np.r_[0.,np.cumsum(x*dt)]
    return (C[h:]-C[:-h])/(t[h:]-t[:-h])
def course(v,up):
    a=unit(v-dot(v,up)[:,None]*up)
    return np.arctan2(dot(np.cross(a[:-1],a[1:]),up),dot(a[:-1],a[1:]))
def diagnostic(n):
    a=data(n);gt=a['gt'];t=a['t'];s=a['stamps'];C=a['T'][:3,2]
    F=Slerp(gt[:,0],R.from_quat(gt[:,4:]))
    m=(s>=max(t[0],gt[0,0]))&(s<=min(t[-1],gt[-1,0]))
    st=s[m];acc=a['acc'][m];Rtrue=F(st)
    # Diagnostic velocity from centered smoothed positions. No synthetic orientation on other datasets.
    vel=CubicSpline(gt[:,0],gaussian_filter1d(gt[:,1:4],.20/np.median(np.diff(gt[:,0])),axis=0),axis=0)
    v=vel(t,1)
    f=Rtrue.apply(acc)
    u=unit(np.mean(f,axis=0)-(vel(st[-1],1)-vel(st[0],1))/(st[-1]-st[0]))
    tm=.5*(t[1:]+t[:-1]);dt=np.diff(t)
    q=F(t.clip(gt[0,0],gt[-1,0]))
    qmid=F(tm.clip(gt[0,0],gt[-1,0]))
    left=unit(np.cross(u,qmid.apply(C)))
    fw=unit(np.cross(left,u))
    rate=course(q.apply(C),u)/dt
    horizontal=v-dot(v,u)[:,None]*u
    v_mid=.5*(horizontal[1:]+horizontal[:-1])
    speed=dot(fw,v_mid)
    lateral=dot(left,v_mid)
    A=np.diff(imu_at(t,st,f),axis=0)/dt[:,None]
    ay=dot(A,left)
    change=np.diff(v,axis=0)/dt[:,None]
    measured=dot(change,left)
    y0=speed*rate
    # Compare correct velocity and yaw to the online geometry/velocity.
    w=Replay(n,[421]) if n in ALL else None
    b=w.b if w is not None else a['pre']
    F2=Slerp(t,R.from_quat(b[:,4:]))
    estF=F2(st).apply(acc)
    up=axes(a,b)['comp'][:-1]
    l=unit(np.cross(up,F2(tm).apply(C)))
    estA=dot(np.diff(imu_at(t,st,estF),axis=0)/dt[:,None],l)
    estV=dot(np.diff(b[:,1:4],axis=0)/dt[:,None],unit(np.cross(l,up)))
    good=(t[:-1]>=st[0]+1)&(t[1:]<=st[-1]-1)
    # Ensure sufficient speed at every step in a diagnostic window.
    valid=good&(speed>=2.)
    rows=[]
    for h in [1,8,40,80,160,320]:
        if h>len(dt):continue
        k=np.r_[0,np.cumsum(~valid)]
        ok=(k[h:]-k[:-h]==0)
        if ok.sum()<3:continue
        def avg(x):return average(x,t,h)[ok]
        def yaw(x):return np.rad2deg(avg(x)/avg(speed))
        v0=avg(speed)
        omega=avg(rate)
        a0=avg(y0);a1=avg(ay)
        def corr(a,b):return np.corrcoef(a,b)[0,1] if min(np.std(a),np.std(b))>0 else np.nan
        # The acceleration required to distinguish a 0.02 deg/s rate bias.
        noise=yaw(ay-y0);total=yaw(estA-estV*rate)
        rows.append(dict(route=n,steps=h,seconds=np.median(t[h:]-t[:-h]),count=ok.sum(),speed=np.median(v0),
                         corr=corr(a0,a1),rate=rms(np.rad2deg(omega)),ideal_rmse=rms(noise),ideal_std=np.std(noise),
                         ideal_offset=np.mean(noise),online_rmse=rms(total),online_std=np.std(total),
                         acc_rms=rms(avg(ay-y0)),signal=np.median(v0)*np.deg2rad(.02),tilt_deg=np.median(v0)*.02/9.81,
                         extra_tilt=rms(yaw(estA-ay)),extra_speed=rms(yaw((speed-estV)*rate)),
                         lateral_rms=rms(yaw(measured-y0)),force_rms=rms(yaw(ay-measured)),lat_velocity=rms(avg(lateral))))
    np.savez_compressed('lateral/'+n+'.npz',t=t,good=good,speed=speed,lateral=lateral,rate=rate,model=y0,ay=ay,observed=estA,estV=estV,change=measured)
    return rows
if __name__=='__main__':
    Path('lateral').mkdir(exist_ok=True)
    save('lateral.csv',sum(map(diagnostic,MOTION),[]))
