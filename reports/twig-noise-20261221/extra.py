from check_innovation import *
from compare_noise import read
def extend():
    manifest=[r for r in read('inventory.csv') if r['group'] not in ['rotation_post','velocity_post','gyro_local','acc_local','innovation_local']]
    for n in cams:
        data=dict(np.load('samples/'+n+'-noise.npz'));d=dict(np.load(cache/f'{n}.npz'))
        post=np.load('samples/'+n+'-post.npy');t=d['t']-d['edges'][0]
        ok=np.flatnonzero(np.isfinite(d['f']).all(1))
        assert np.all(np.diff(ok)==1) and len(ok)-2==len(post)
        def add(group,axis,tt,v):
            good=np.isfinite(v);x=v[good];data[group+'_'+axis]=np.c_[tt[good],x]
            manifest.append(dict(route=n,group=group,axis=axis,unit='relative',count=len(x),median=np.median(x),mad=np.median(abs(x-np.median(x))),p99_abs=np.percentile(abs(x),99)))
        for j in range(6):add('rotation_post' if j<3 else 'velocity_post','xyz'[j%3],t[ok[2:]],post[:,j])
        for k in ('gyro','acc'):
            for axis in 'xyz':
                time,x=data[k+'_hf_'+axis].T
                # Causal estimate from previous one-second block only.
                u=np.full(len(x),np.nan)
                for sec in range(1,int(time[-1])+1):
                    a,b,c=np.searchsorted(time,[sec-1,sec,sec+1])
                    if b-a<25:continue
                    sigma=1.4826*np.median(abs(x[a:b]-np.median(x[a:b])))
                    if sigma>1.e-10:u[b:c]=x[b:c]/sigma
                add(k+'_local',axis,time,u)
        time,x=data['innovation_-'].T;u=np.full(len(x),np.nan)
        for i,ti in enumerate(time):
            a,b=np.searchsorted(time,[ti-18.,ti-6.])
            if b-a<15:continue
            sigma=1.4826*np.median(abs(x[a:b]-np.median(x[a:b])))
            if sigma>1.e-6:u[i]=x[i]/sigma
        add('innovation_local','-',time,u)
        np.savez_compressed('samples/'+n+'-noise.npz',**data)
    save('inventory.csv',manifest)
if __name__=='__main__':extend()
