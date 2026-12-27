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
def synthetic(n):
    o=read_obs(n);w=o['omega'];t=o['t'][1:]-o['t'][0]
    rows=[]
    for case in ['constant','step','visual']:
        # Identical observations for gyro and vision cases.
        b=np.deg2rad(.1);k=.005 if case!='step' else .005*np.where(t<=t[-1]/2,1,-1)
        u=(1+k)*w+b
        obs=dict(o,omega=u,graph=w-u)
        for tag,kw in [('static',{'diffusion':0}),('rw',{}),('smooth',{'tau':1.}),('slow',{'tau':5.})]:
            x=estimate(obs,**kw)
            c=x[:,0]+x[:,1]*u
            err=c-(w-u if case!='visual' else 0.)
            mask=(t>t[-1]/2)&np.isfinite(u)
            rows.append(dict(route=n,model=tag,case=case,k_end_pct=x[-1,1]*100,b_end_dps=np.rad2deg(x[-1,0]),
                    rmse=np.rad2deg(np.mean(err[mask]**2)**.5),raw_rmse=np.rad2deg(np.mean((err[mask]-c[mask])**2)**.5)))
    return rows
if __name__=='__main__':
    save('forecast.csv',sum([forecast(n) for n in ('m3ed','ponds','sand','city')],[]))
    save('synthetic.csv',sum([synthetic(n) for n in ROUTES],[]))
