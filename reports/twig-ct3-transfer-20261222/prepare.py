"""Combine overlapping predictions without merging different target pixels."""
import os,sys,time,cv2,numpy as np
from pathlib import Path
from gate import CycleGate
cv2.setNumThreads(1)
def combine(out,num):
    preds={}
    born={}
    last={}
    for k in range(0,num-9,2):
        data=dict(np.load(out/f'{k:04d}.npz'))
        q=data['queries']
        for s in range(0,10,2):
            cols=np.flatnonzero(q[:,0]==s)
            source=k+s
            xy=q[cols,1:]
            if source not in born:born[source]=xy
            else:np.testing.assert_array_equal(born[source],xy)
            for rel in range(s+1,10):
                for slot,c in enumerate(cols):
                    key=source,slot,k+rel
                    last[key]=data['vis'][rel,c]
                    if last[key]:preds.setdefault(key,[]).append(data['tracks'][rel,c])
    keys=sorted(u for u in last if last[u])
    assert len(keys)>0
    src=np.array([born[s][c] for s,c,t in keys])
    coords=np.full((len(keys),5,2),np.nan)
    count=np.array([len(preds[u])for u in keys])
    for h,u in enumerate(keys):coords[h,:count[h]]=preds[u]
    mean=np.nansum(coords,axis=1)/count[:,None]
    spread=2+np.nansum((coords-mean[:,None])**2,axis=(1,2))/np.maximum(1,count-1)
    return np.array(keys),born,src,coords,count,spread

def gate_sequence(images,born,keys,window=10):
    gate=CycleGate(window)
    fb=np.full(len(keys),np.inf);lk=np.full((len(keys),2),np.nan);timing=[]
    for f,im in enumerate(images):
        xy=born.get(f,np.empty((0,2)))
        tic=time.perf_counter()
        ids,y,e=gate.advance(f,im,f*100+np.arange(len(xy)),xy)
        timing.append((time.perf_counter()-tic)*1000)
        idx=np.flatnonzero(keys[:,2]==f)
        if len(idx):
            look=np.full((f+1)*100,-1);look[ids]=np.arange(len(ids))
            cols=look[keys[idx,0]*100+keys[idx,1]]
            valid=cols>=0
            fb[idx[valid]]=e[cols[valid]];lk[idx[valid]]=y[cols[valid]]
    return fb,lk,np.asarray(timing)
def collect(spec):
    n,start,num=spec.split(':');start=int(start);num=int(num)
    out=Path('runs')/(n+'-'+str(start));root=Path(os.environ['FRAMES'])/n
    keys,born,src,coords,count,spread=combine(out,num)
    imu=np.load(root/'imu.npz')
    gtpath=root/'reference.npz' if (root/'reference.npz').exists()else Path('../twig-parallax-20261221/inputs')/(n+'-ref.npz')
    g=np.load(gtpath)['gt']
    t=imu['clock'][start:start+num];assert g[0,0]<t[0] and g[-1,0]>t[-1]
    sel=(imu['stamps']>=t[0]-.2)&(imu['stamps']<=t[-1]+.2)
    s,c,j=keys.T
    m=np.empty(len(s),dtype=[(field,'f8')for field in ('source','target','point_id','source_s','target_s','uncertainty_px')])
    m['source']=s;m['target']=j;m['point_id']=s*100+c;m['source_s']=t[s];m['target_s']=t[j];m['uncertainty_px']=np.sqrt(spread)
    def image(k,side):return cv2.imread(str(root/f'{start+k:05d}-{side}.png'),0)
    left=[image(f,0)for f in range(num)]
    fb,lk,timing=gate_sequence(left,born,keys)
    stereo=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    rho=np.zeros(len(s))
    offset=0 if n.startswith('spot')else 1.5
    for f in np.unique(s):
        disp=stereo.compute(left[f],image(f,1))/16
        u,v=src[s==f].astype(int).T
        z=disp[v,u]
        rho[s==f]=np.where(z>.5,(z+offset)/float(imu['fb']),0)
    assert np.isfinite(coords[:,:,0]).sum()==count.sum()
    print(n,len(m),len(t),len(np.unique(np.r_[s,j])),(rho>0).sum(),np.percentile(timing,[50,95]),flush=True)
    mid=num//2
    cv2.imwrite('inputs/'+n+'.png',left[mid])
    np.savez_compressed('inputs/'+n,meta=m,coords=coords,count=count,src=src,rho=rho,fb=fb,lk=lk,timing=timing,
        K=imu['K'],T=imu['T'],stamps=imu['stamps'][sel],rates=imu['rates'][sel],time=t,gt=g[(g[:,0]>=t[0]-.3)&(g[:,0]<=t[-1]+.3)],offset=offset,fxB=imu['fb'])
if __name__=='__main__':
    for spec in sys.argv[1:] or Path('clips.txt').read_text().split():collect(spec)
