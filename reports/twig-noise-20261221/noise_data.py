"""Sensor proxies and signed residuals. Every series is separated by route and axis."""
from check_innovation import *
from data import cal,runs
import zipfile,io
here=Path(__file__).resolve().parent
sample=here/'samples'
def noise_data(n):
    a=load(n); d=dict(np.load(cache/f'{n}.npz'))
    o=dict(np.load(OLD/f'signals/{n}-obs.npz'))
    p=d['poses'];start,end=p[[0,-1],0]
    def data(group,t,x,unit):
        x=np.asarray(x);x=x[:,None] if x.ndim==1 else x
        res={}
        for i,col in enumerate(x.T):
            valid=np.isfinite(t)&np.isfinite(col)
            if np.sum(valid)>=80:
                res[(group,'xyz'[i] if x.shape[1]>1 else '-',unit)]=(t[valid],col[valid])
        return res
    out={}
    X=np.load(sample/(n+'-pixels.npy'))
    out.update(data('KLT',X[:,0],X[:,1:3],'px'))
    out.update(data('KLT_white',X[:,0],X[:,3:5],'nominal'))
    if n in runs:
        _,k,tag=runs[n]
        with zipfile.ZipFile(cal/('depth'+k+'.zip')) as ar:
            v=np.load(io.BytesIO(ar.read(tag+'/samples.npz')))['a'].astype(float)
        v=v[(v[:,4]>=5)&(v[:,5]<1.1)]
        out.update(data('disp',v[:,9]*.12,v[:,2]+1.5-v[:,3],'px'))
        # Within-frame diagnostic only. This is NOT a causal correction using LiDAR.
        r=v[:,2]+1.5-v[:,3]
        for ix in np.split(np.arange(len(r)),np.flatnonzero(np.diff(v[:,9]))+1):
            if len(ix)<10:r[ix]=np.nan
            else:r[ix]-=np.median(r[ix])
        out.update(data('disp_frame',v[:,9]*.12,r,'px'))
    for tag,T,values,u in [('acc',a['stamps'],a['acc'],'m/s2'),('gyro',o['stamps'],o['rates'],'rad/s')]:
        good=(T>=start)&(T<=end);tt=T[good]-start;v=values[good]
        ii=np.arange(1,len(tt)-1,3)
        gap=np.median(np.diff(tt))
        ii=ii[np.maximum(tt[ii+1]-tt[ii],tt[ii]-tt[ii-1])<2*gap]
        alpha=((tt[ii]-tt[ii-1])/(tt[ii+1]-tt[ii-1]))[:,None]
        err=(v[ii]-(1-alpha)*v[ii-1]-alpha*v[ii+1])/np.sqrt(1+(1-alpha)**2+alpha**2)
        out.update(data(tag+'_hf',tt[ii],err,u))
        # One-second blocks with small GT excursion; reject blocks with large mean rotation.
        quiet=[];ticks=[]
        for sec in range(int(end-start)):
            g=a['gt'];gg=g[(g[:,0]>=start+sec)&(g[:,0]<start+sec+1),:4]
            if len(gg)<4 or gg[-1,0]-gg[0,0]<.65 or np.max(np.linalg.norm(gg[:,1:]-gg[0,1:],axis=1))>.03:continue
            i0,i1=o['stamps'].searchsorted([start+sec,start+sec+1])
            if i1-i0<50 or np.linalg.norm(np.mean(o['rates'][i0:i1],axis=0))>.03:continue
            lo,hi=tt.searchsorted([sec,sec+1])
            ticks.extend(tt[lo:hi]);quiet.extend(v[lo:hi]-np.mean(v[lo:hi],0))
        if len(quiet)>0:out.update(data(tag+'_quiet',np.array(ticks),np.array(quiet),u))
    # Exactly the target in velocity_window._pair, before optimizing increments.
    gyro=a['gyro'][1:len(p):2];rot=Rotation.from_quat(p[1::2,4:]);gr=Rotation.from_quat(gyro[:,:4])
    valid=gyro[:,4].astype(bool)&np.isfinite(d['f']).all(1)
    ix=np.flatnonzero(valid[1:]&valid[:-1])
    ang=(rot[ix]*gr[ix].inv()*gr[ix+1]*rot[ix+1].inv()).as_rotvec()
    time=d['t']-start;dt=np.diff(time)[ix]
    out.update(data('rotation',time[ix+1],ang,'rad'))
    raw=np.diff(d['f']-d['v'],axis=0)[ix]
    err=[]
    for i,ti in enumerate(time[ix+1]):
        k=time[ix+1].searchsorted(ti-3.)
        err.append(raw[i]-dt[i]*np.median(raw[k:i]/dt[k:i,None],axis=0) if i-k>=5 else np.full(3,np.nan))
    out.update(data('velocity',time[ix+1],np.array(err),'m/s'))
    # Innovation BEFORE the update in the disparity KF. H = -h.
    state=0.;P=.09;seq=[]
    for ti,(y,w,dt,_),h in zip(time,d['z'],d['h']):
        if dt==0:state=0.;P=.09;continue
        P+=(.005/.15)**2*dt
        H=-h;nu=y-H*state
        if w>0:seq.append([ti,nu,nu/np.sqrt(1/w+P*H*H)])
        P/=1+w*H**2*P
        state+=P*H*w*nu
    tt,x,norm=np.array(seq).T
    out.update(data('innovation',tt,x*100,'pp'))
    out.update(data('innovation_std',tt,norm,'nominal'))
    out.update(data('innovation_info',tt[d['z'][d['z'][:,2]>0,1]>=1],100*x[d['z'][d['z'][:,2]>0,1]>=1],'pp'))
    return out
if __name__=='__main__':
    manifest=[]
    for n in cams:
        data=noise_data(n);res={}
        for (group,axis,unit),(t,x) in data.items():
            name=group+'_'+axis;res[name]=np.c_[t,x]
            manifest.append(dict(route=n,group=group,axis=axis,unit=unit,count=len(x),median=np.median(x),mad=np.median(abs(x-np.median(x))),p99_abs=np.percentile(abs(x),99)))
        np.savez_compressed(sample/(n+'-noise.npz'),**res)
        print(n,{key:len(res[key]) for key in res if key in ['acc_quiet_x','innovation_-','innovation_info_-','disp_-']},flush=True)
    save('inventory.csv',manifest)
