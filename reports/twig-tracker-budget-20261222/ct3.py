import numpy as np,csv
def aggregate(coords,count):
    # No GT. Keep availability and the same visible rows as latest.
    ix=np.arange(len(coords))
    valid=np.arange(coords.shape[1])[None,:]<count[:,None]
    assert np.array_equal(valid,np.isfinite(coords).all(2))
    distance=np.linalg.norm(coords[:,:,None]-coords[:,None,:],axis=-1)
    cost=np.nansum(distance,axis=2)
    cost[~valid]=np.inf
    medoid=cost.shape[1]-1-np.argmin(cost[:,::-1],axis=1)
    return dict(latest=coords[ix,count-1],first=coords[:,0],mean=np.nanmean(coords,axis=1),median=np.nanmedian(coords,axis=1),medoid=coords[ix,medoid])
def report(key="ct3",prefix=""):
    z=np.load('inputs/'+key+'.npz')
    meta=z['meta'];line=z['line'];count=z['count'];coords=z['coords']
    proposals=aggregate(coords,count)
    def err(v):return abs(np.sum(v*line[:,:2],axis=1)+line[:,2])
    E={k:err(v)for k,v in proposals.items()}
    E['oracle']=np.nanmin(abs(np.sum(coords*line[:,None,:2],axis=2)+line[:,None,2]),axis=1)
    np.testing.assert_allclose(E['latest'],meta['GT_epipolar_error_px'],atol=1.e-6,rtol=0.)
    age=meta['track_age_frames'];all_rows=np.ones(len(age),bool)
    rows=[]
    for group,mask in [('all',all_rows),('short',age<=3),('medium',(age>=4)&(age<=6)),('long',age>=7),('many',count>=3)]:
        for name,value in E.items():
            for t in (1,2,3,5):
                v=value[mask];base=E['latest'][mask]
                bad=base>t;new=v>t
                b=(meta['target_s'][mask]//2).astype(int)
                k=np.bincount(b)
                diff=np.bincount(b,weights=bad.astype(float)-new)
                ix=np.random.default_rng(42).integers(len(k),size=(3000,len(k)))
                lo,hi=np.percentile(diff[ix].sum(1)/np.maximum(1,k[ix].sum(1)),[2.5,97.5])
                rows.append(dict(group=group,model=name,threshold=t,N=len(v),bad=bad.sum(),rescued=(bad&~new).sum(),spoiled=(~bad&new).sum(),remaining=new.sum(),
                            mae=v.mean(),med=np.median(v),p95=np.percentile(v,95),lo=lo,hi=hi))
    with open(prefix+'ct3.csv','w')as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':report();report('hold','hold_');report("inclusive","inclusive_")
