"""Rebuild revision histories from a disjoint interval. Reuse acquisition/extrinsic alignment."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation,Slerp
from tools.native_joint.revisions import canonical_observations
from collections import defaultdict
def gather(start,stop,path,minimum=2):
    packs=sorted(Path(path).glob('frame_*.npz'))
    samples=defaultdict(list)
    for file in packs:
        end=int(file.stem.split('_')[-1])-1
        if end>stop or end-11<start:continue
        z=np.load(file);q=z['queries'][0];tracks=z['tracks'][0];visibility=z['visibility'][0]
        np.testing.assert_array_equal(q[:,0],np.repeat(np.arange(0,12,2),100))
        for j in range(1,12):
            i=np.flatnonzero(q[:,0]<j)
            source=end-11+q[i,0].astype(int)
            for name,d in dict(source=source,target=np.full(len(i),end-11+j),point=100*source+i%100,pred=np.full(len(i),end),
                                  xy=tracks[j,i],query=q[i,1:],visible=visibility[j,i]>.5).items():
                samples[name].append(d)
    d={k:np.concatenate(v)for k,v in samples.items()}
    select=canonical_observations(d['source'],d['target'],d['point'],d['xy'],np.repeat(d['visible'][:,None],2,axis=1),d['pred'],available_prediction=stop)
    use=d['visible'][select.indices]&(select.valid_revision_count>=minimum)
    a=select.indices[use]
    coords=np.full((len(a),6,2),np.nan)
    keys={(d['point'][k],d['target'][k]):j for j,k in enumerate(a)}
    cnt=np.zeros(len(a),int)
    for k in np.flatnonzero(d['visible']):
        j=keys.get((d['point'][k],d['target'][k]))
        if j is not None:
            assert np.array_equal(d['query'][a[j]],d['query'][k])
            coords[j,cnt[j]]=d['xy'][k]
            cnt[j]+=1
    np.testing.assert_array_equal(cnt,select.valid_revision_count[use])
    np.testing.assert_allclose(coords[np.arange(len(a)),cnt-1],d['xy'][a])
    obs=np.load('inputs/m3ed-obs.npz')
    t=obs['t'];K=obs['K'];T=obs['T'];g=np.load('inputs/m3ed-klt.npz')['gt']
    old=np.load('inputs/ct3.npz')['meta']
    meta=np.zeros(len(a),dtype=old.dtype)
    for name,key in [('source','source'),('target','target'),('point_id','point'),('prediction','pred')]:
        meta[name]=d[key][a]
    meta['source_s']=t[d['source'][a]-34];meta['target_s']=t[d['target'][a]-34]
    meta['track_age_frames']=meta['target']-meta['source']
    meta['revisions']=cnt;meta['uncertainty_px']=np.sqrt(np.trace(select.covariance_px2[use],axis1=1,axis2=2))
    meta['low_confidence']=meta['GT_epipolar_error_px']=np.nan
    name='pathA' if start==35 else 'pathB'
    src=d['query'][a]
    import cv2,os
    cv2.setNumThreads(1)
    directory=Path(os.environ['FRAMES'])/'m3ed'
    fb=float(np.load(directory/'imu.npz')['fb'])
    stereo=cv2.StereoSGBM_create(minDisparity=0,numDisparities=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,disp12MaxDiff=1,mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    rho=np.zeros(len(meta))
    chk=[]
    for i in range(start-34,stop-34):
        sel=meta['source']==i+34
        if not sel.any() and i%2:continue
        disp=stereo.compute(*[cv2.imread(str(directory/f'{i:05d}-{k}.png'),0) for k in (0,1)])/16
        if not i%2:
            r=obs['rows'][obs['cut'][i//2-1] if i else 0:obs['cut'][i//2]]
            r=r[r[:,0]==0]
            x,y=r[:,2:4].T.astype(int)
            chk.extend(abs(disp[y,x]+1.5-r[:,-1]*fb))
        u,v=np.rint(src[sel]).astype(int).T
        z=disp[v,u]
        rho[sel]=np.where(z>0.5,(z+1.5)/fb,0)
    print(name,len(a),(rho>0).sum(),len(chk),np.percentile(chk,[50,95,100]))
    np.savez_compressed('inputs/'+name,coords=coords,meta=meta,src=src,count=cnt,rho=rho)
    from positions import run
    run(name)
if __name__=='__main__':
    import os
    for start,stop in [(35,238),(239,322)]:gather(start,stop,os.environ['CACHE'],1)
