"""One-second IMU scale diagnostic. Within-second split is descriptive, not an online feature."""
import numpy as np
from fit_conditional import routes,save,P
import math
def examine():
    out=[]
    for n in routes:
        # Non-overlapping raw IMU triples, original timestamps from the previous audit.
        source=P/'data'/f'{n}-hf.npz'
        if not source.exists():
            o=np.load(P.parent/'twig-noise-20261221'/'samples'/f'{n}-noise.npz')
            np.savez_compressed(source,**{k:o[k] for k in o.files if '_hf_' in k})
        z=np.load(source)
        for group in ('acc_hf','gyro_hf'):
            for axis in 'xyz':
                time,x=z[group+'_'+axis].T
                v=[];test=[];std=[];local=[];training=[];lagged=[];lag_local=[];last=-2
                def advantage(x,y):
                    # nll Normal minus nll Laplace
                    s=max(1e-10,np.std(x));m=np.median(x);b=max(1e-10,np.mean(abs(x-m)))
                    return np.log(np.sqrt(2*np.pi)*s)+.5*((y-np.mean(x))/s)**2-np.log(2*b)-abs(y-m)/b
                for sec in range(int(time[-1])):
                    a,b=time.searchsorted([sec,sec+1]);xx=x[a:b]
                    if len(xx)<30:continue
                    train=xx[::2];check=xx[1::2]
                    u=train.var(ddof=1)
                    if u<=1e-16:continue
                    if last==sec-1:
                        lagged.extend(advantage(prev,check));lag_local.extend(advantage(train,check))
                    last=sec;prev=xx
                    training.extend(train);local.extend(advantage(train,check));v.append(u);test.extend(check);std.extend((check-train.mean())/np.sqrt(u*(1+1/len(train))))
                v=np.array(v);test=np.array(test);std=np.array(std)
                assert len(v)>20
                scores=[]
                for split in np.array_split(np.arange(len(v)),4):
                    train=np.delete(v,split);hold=v[split];m=train.mean()
                    lv=np.log(train);mu=lv.mean();sd=lv.std()
                    ne=np.log(m)+hold/m
                    nl=np.log(hold*sd*np.sqrt(2*np.pi))+.5*((np.log(hold)-mu)/sd)**2
                    scores.extend(ne-nl)
                def shape(y):return np.percentile(abs(y-np.median(y)),99)/np.median(abs(y-np.median(y)))
                out.append(dict(route=n,task=group,axis=axis,blocks=len(v),cv=v.std()/v.mean(),relative_median=np.median(v)/np.mean(v),
                         nll_exp_minus_lognormal=np.mean(scores),global_N_minus_L=advantage(np.array(training),test).mean(),local_N_minus_L=np.mean(local),lag_N_minus_L=np.mean(lagged),tail_raw=shape(test),tail_local=shape(std)))
    save('mixture.csv',out)
    for task in ('acc_hf','gyro_hf'):
        rows=[r for r in out if r['task']==task]
        print(task, 'lognormal',sum(r['nll_exp_minus_lognormal']>0 for r in rows),len(rows))
        for m in ['global_N_minus_L','local_N_minus_L','lag_N_minus_L']:
            print(m,'Gaussian wins',sum(r[m]<0 for r in rows),np.median([r[m] for r in rows]))
        for m in ['cv','relative_median','tail_raw','tail_local']:
            print(m,np.round(np.percentile([r[m] for r in rows],[25,50,75]),2))
if __name__=='__main__':examine()
