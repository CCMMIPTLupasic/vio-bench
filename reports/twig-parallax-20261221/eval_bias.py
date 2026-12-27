from joint import estimate_bias,MODES
from correlations import truth,ROUTES,save,read_obs,acf
import numpy as np
def mean_rms(r):
    return float(np.mean(r**2)**.5) if len(r) else np.nan
def compare():
    stats=[];signs=[];episodes=[];details=[]
    for n in ROUTES[:4]:
        o,gt=truth(n)
        sigma=np.load('result/'+n+'-sigma.npy')
        t=o['t'];dt=o['dt'];w=o['omega']
        error=np.rad2deg(o['klt']-gt)
        valid=np.isfinite(error+sigma+o['graph'])
        # A diagnostic separation of adjacent pairs: no common frames between steps t and t+2.
        for tag,mask in [('all',valid),('positive',valid&(w>0)),('negative',valid&(w<0))]:
            y=error[mask]
            signs.append(dict(route=n,group=tag,n=len(y),mean_dps=y.mean(),median_dps=np.median(y),positive_pct=100*np.mean(y>0),lag1=acf(error,1),lag2=acf(error,2)))
        states={name:estimate_bias(o,sigma,tau) for name,tau in MODES.items()}
        states['gaussian']=estimate_bias(o,sigma,1.,nu=np.inf)
        states['independent']=estimate_bias(o,sigma,1.,shared=0.)
        states['old']=np.column_stack((o['old'],np.zeros(len(w)),np.zeros(len(w))))
        for j in range(len(error)):
            details.append(dict(route=n,idx=j,start=t[j],error=error[j],omega=np.rad2deg(w[j]),graph=np.rad2deg(o['graph'][j]-gt[j]),est=np.rad2deg(states['short'][j,2]),long_est=np.rad2deg(states['long_visual'][j,2])))
        for j in range(0,len(dt)-9,10):
            l=slice(j,j+10)
            if valid[l].all():
                episodes.append(dict(route=n,start=t[j],end=t[j+10],measured=dt[l]@error[l],graph=dt[l]@np.rad2deg(o['graph'][l]-gt[l]),
                                     turn=dt[l]@np.rad2deg(w[l]+gt[l]),predicted=dt[l]@np.rad2deg(states['short'][l,2]),
                                     positives=int((error[l]>0).sum())))
        for tag,x in states.items():
            est=np.rad2deg(x[:,2]);res=error[valid]-est[valid]
            raw=error[valid]
            errs=[];turns=[]
            for j in range(1,len(dt)-9,10):
                l=slice(j,j+10)
                if not np.isfinite(w[j-1:j+10]+gt[j-1:j+10]).all():continue
                errs.append(np.rad2deg(dt[l]@(x[j-1,0]+x[j-1,1]*w[l]-gt[l])))
                turns.append(abs(np.rad2deg(dt[l]@w[l]))>10)
            errs=np.asarray(errs)
            stats.append(dict(route=n,model=tag,count=len(res),visual_rmse=mean_rms(res),avg=res.mean(),mae=np.mean(abs(res)),corr=np.corrcoef(raw,est[valid])[0,1] if np.std(est[valid]) else np.nan,
                              n_gyro=len(errs),gyro_rmse=mean_rms(errs),nturn=sum(turns),turn_rmse=mean_rms(errs[turns])))
    save('bias_angles.csv',stats);save('bias_sign.csv',signs);save('episodes.csv',episodes);save('series.csv',details)
    for tag in states:
        g=[r for r in stats if r['model']==tag]
        print(tag,np.round([r['visual_rmse'] for r in g],4),np.round([np.average([r[metric]**2 for r in g],weights=[r[cnt] for r in g])**.5 for metric,cnt in [('visual_rmse','count'),('gyro_rmse','n_gyro'),('turn_rmse','nturn')]],5))
if __name__=='__main__':compare()
