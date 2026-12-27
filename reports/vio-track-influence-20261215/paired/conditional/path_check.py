"""Inspect drift of the fused path under a common coordinate alignment."""
from analyze import np,here,Rotation,matches,write_csv
from tools.track_influence.conditional import combine

def run():
 rows=[]
 with np.load(here/'poses.npz') as data:
    for ds in ('park','m3ed'):
        with np.load(here.parents[2]/'vio-window-study-20261212'/(ds+'.npz')) as file:gt,lever=file['gt'],file['lever']
        A,B,out=(data[ds+'_'+key] for key in ('shared-a','shared-b','shared'))
        j,i=matches(out[:,0],gt[:,0])
        t=out[:,0]-out[0,0]
        g=gt[i,1:4]
        traces={}
        for key,p in [('full',data[ds+'_full']),('a',A),('b',B),('fused',out)]:
            x=p[j,1:4]+Rotation.from_quat(p[j,4:8]).apply(lever)
            align,_=Rotation.align_vectors(g-g.mean(0),x-x.mean(0))
            traces[key]=np.linalg.norm(align.apply(x-x.mean(0))-g+g.mean(0),axis=1)
        # Compare A and B left-increment mapping. The rigid-basis difference at
        # the initial timestamp is unobservable. Subtract that constant transform.
        R=Rotation.from_quat(A[:,4:8])*Rotation.from_quat(B[:,4:8]).inv()
        rot=np.rad2deg((R*R[0].inv()).magnitude())
        vec=np.diff(B[:,1:4],axis=0)
        dev=(R[:-1].apply(vec)-R[0].apply(vec))
        delta=np.vstack([np.zeros((1,3)),dev.cumsum(axis=0)])
        np.testing.assert_allclose(delta,out[:,1:4]-out[0,1:4]-R[0].apply(B[:,1:4]-B[0,1:4]),atol=2e-8,rtol=0)
        err=np.linalg.norm(delta,axis=1)
        print(ds,'end diff(m)',err[-1],'end deg',rot[-1],'max deg',rot.max())
        changes=[]
        for start in range(0,int(t[-1])+1,10):
            a,b=np.searchsorted(t,[start,start+10]).clip(max=len(t)-1)
            mask=(t[j]>=start)&(t[j]<start+10)
            def rms(v):return float(np.sqrt(np.mean(v[mask]**2))) if mask.any() else ''
            rows.append(dict(ds=ds,start=start,end=t[b],gt_count=mask.sum(),degree=rot[b],diff_m=err[b],change_m=np.linalg.norm(delta[b]-delta[a]),**{k:rms(v) for k,v in traces.items()}))
            changes.append((rows[-1]['change_m'],start))
        print('segments',sorted(changes,reverse=True)[:3])
 write_csv(here/'path.csv',rows)
if __name__=='__main__':run()
