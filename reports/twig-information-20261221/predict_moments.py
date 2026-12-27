"""Forecast the correction to the next ~1.2 s of measured gyro increments.
Use reference rotations only for evaluation. Each test starts before its first measurement.
"""
from state import *
from diagnose import reference
from scipy.spatial.transform import Rotation as R
from replay import ROUTES,save
def forecast(n):
    o=read_obs(n)
    t=o['t'];w=o['omega'];dt=o['dt']
    G,_,up,valid=reference(n,t)
    raw=np.load('result/'+n+'-epi.npz')['gyro']
    delta=(G[:-1].inv()*G[1:])*R.from_rotvec(np.nan_to_num(raw)).inv()
    gt=(delta.as_rotvec()*o['axis']).sum(axis=1)/dt
    ok=np.isfinite(w)&valid[:-1]&valid[1:]&np.isfinite(gt)
    a=estimate(o)
    zero=w*0
    states={'raw':np.c_[zero,zero],'existing':np.c_[o['old'],zero],
            'random_walk':a,'smooth':estimate(o,tau=1.),'static':estimate(o,diffusion=0.),
            'klt':estimate(o,source='klt'),'bias_only':estimate(o,gain_prior=0.),
            'slow':estimate(o,tau=5.),'block':estimate(o,block=1.)}
    from moments import track
    for m in ('equal','dual','long','null','output','null_long','null_output'):
        x=track(o,m)
        if m.endswith('output'):
            old=np.nan_to_num(o['old'])
            x[:,0]=old+(x[:,0]-old)*x[:,2]
            x[:,1]*=x[:,3]
        states[m]=x
    result=[]
    print(n,'GT slope %, intercept deg/s',np.polyfit(w[ok],gt[ok],1)*[100,180/np.pi])
    for m,x in states.items():
        errors=[];base=[];turn=[]
        for j in range(1,len(dt)-9,10):
            l=slice(j,j+10)
            if not ok[l].all() or not ok[j-1]:continue
            dw=w[l];d=dt[l]
            truth=d@gt[l];p=d@(x[j-1,0]+x[j-1,1]*dw)
            errors.append(np.rad2deg(p-truth));base.append(np.rad2deg(truth))
            turn.append(abs(np.rad2deg(d@dw))>10)
        e=np.array(errors);turn=np.array(turn)
        rmse=lambda v:np.mean(v**2)**.5 if len(v) else np.nan
        result.append(dict(route=n,model=m,count=len(e),rmse=rmse(e),mae=np.mean(abs(e)),nturn=int(turn.sum()),rmse_turn=rmse(e[turn]),mean=e.mean()))
    print('RMSE',np.round([z['rmse'] for z in result],5))
    print('turn',np.round([z['rmse_turn'] for z in result],5))
    return result
if __name__=='__main__':
    save('moment_forecast.csv',sum(map(forecast,ROUTES[:4]),[]))
