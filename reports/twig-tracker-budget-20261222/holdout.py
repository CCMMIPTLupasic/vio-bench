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
    for name in ('source','target'):
        good=old[name]>=34
        np.testing.assert_allclose(t[old[name][good].astype(int)-34],old[name+'_s'][good],atol=1.e-8,rtol=0.)
    assert start>old['prediction'].max()
    meta=np.zeros(len(a),dtype=old.dtype)
    for name,key in [('source','source'),('target','target'),('point_id','point'),('prediction','pred')]:
        meta[name]=d[key][a]
    meta['source_s']=t[d['source'][a]-34];meta['target_s']=t[d['target'][a]-34]
    meta['track_age_frames']=meta['target']-meta['source']
    meta['revisions']=cnt;meta['uncertainty_px']=np.sqrt(np.trace(select.covariance_px2[use],axis1=1,axis2=2))
    meta['low_confidence']=np.nan
    def pose(ts):
        R=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(ts)
        p=np.column_stack([np.interp(ts,g[:,0],v)for v in g[:,1:4].T])+R.apply(T[:3,3])
        return p,R*Rotation.from_matrix(T[:3,:3])
    p,U=pose(meta['source_s']);q,V=pose(meta['target_s'])
    r=V.inv().apply(p-q)
    src=d['query'][a]
    inv=np.linalg.inv(K)
    ray=np.einsum('ij,nj->ni',inv,np.c_[src,np.ones(len(a))])
    line=np.einsum('ji,nj->ni',inv,np.cross(r,V.inv().apply(U.apply(ray))))
    ok=np.linalg.norm(r,axis=1)>=.02
    line/=np.maximum(1.e-15,np.linalg.norm(line[:,:2],axis=1)[:,None])
    meta['GT_epipolar_error_px']=abs((d['xy'][a]*line[:,:2]).sum(1)+line[:,2])
    np.savez_compressed('inputs/hold.npz' if minimum==2 else 'inputs/inclusive.npz',coords=coords[ok],meta=meta[ok],src=src[ok],count=cnt[ok],line=line[ok])
    print(len(a),ok.sum(),meta['source_s'][ok].min(),meta['target_s'][ok].max())
if __name__=='__main__':
    for minimum in [2,1]: gather(239,322,'../vio-native-joint-20261211-131557/snapshot-final/input-reference/m3ed-original-cache/track_cache',minimum)
