from experiment_offset import *
from dataclasses import replace
def times(n):
    rows=[];cfg=configs['soft'];a=load(n);z=sequence(n)
    trace=filter_trace(z,cfg)
    # Counterfactuals matching the marginal distribution or mean of the applied prior.
    gt=a['gt']
    for tag in ('fixed_mean','reverse','delay_10','forward','backward','random50','noise1','noise2'):
        q=trace.copy()
        if tag=='fixed_mean':q[:,2]=trace[:,2].mean()
        elif tag=='reverse':q[:,2]=trace[::-1,2]
        elif tag=='delay_10':
            j=np.searchsorted(z[:,0],z[:,0]-10.,side='right')-1
            q[:,2]=np.where(j<0,0.,trace[j,2])
        else:
            b=z.copy()
            if tag=='forward':b[:,[2,4]]=-99
            if tag=='backward':b[:,[1,3]]=-99
            if tag=='random50':b[np.random.default_rng(20).random(len(z))<.5,1:]=-99
            if tag in ('noise1','noise2'):
                b[:,1:]+=np.random.default_rng(int(tag[-1])).normal(0,.15,b[:,1:].shape)
            q=filter_trace(b,cfg)
        p=replay(a,q);r=score(n,a,tag,p)
        np.savez_compressed(root/'runs'/(n+'-'+tag+'.npz'),p=p,trace=q)
        print(n,tag,round(r['ape'],4),round(r['change'],2),flush=True)
        rows.append(r)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:save('control.csv',sum(pool.map(times,runs),[]))
