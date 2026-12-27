"""Fixed rotation two-view translation axis. Fitted from pixel bearings only."""
from ct3 import aggregate,np,csv
from scipy.spatial.transform import Rotation,Slerp
from tools.native_joint.motion_bias import integrate
def estimate(x,y,f,weight,ix,n):
    cross=np.cross(x,y)
    outer=np.einsum('ni,nj->nij',cross,cross).reshape(len(x),9)
    w=weight
    for j in range(7):
        N=np.stack([np.bincount(ix,q*w,minlength=n)for q in outer.T],axis=1).reshape(n,3,3)
        v=np.linalg.eigh(N)[1][:,:,0]
        if j==6:return v
        dot=np.sum(cross*v[ix],axis=1)
        h=np.cross(v[ix],x)[:,:2]/f
        # IRLS on the point-to-epipolar-line distance, Cauchy scale 1 pixel.
        w=weight/np.maximum(np.sum(h*h,axis=1)+dot**2,1e-16)
def run(key="ct3",prefix=""):
    data=np.load('inputs/'+key+'.npz')
    meta=data['meta'];src=data['src']; coords=data['coords'];counts=data['count']
    obs=np.load('inputs/m3ed-obs.npz')
    K=obs['K'];T=obs['T'];g=np.load('inputs/m3ed-klt.npz')['gt']
    pairs,ix,cnt=np.unique(np.c_[meta['source_s'],meta['target_s']],axis=0,return_counts=True,return_inverse=True)
    a,b=pairs.T
    ix=ix.ravel()
    t=np.unique(pairs.ravel())
    body=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(t)
    cam=Rotation.from_matrix(T[:3,:3])
    rgb=body*cam
    gyro=integrate(t,obs['stamps'],obs['rates'])*cam
    p=np.column_stack([np.interp(t,g[:,0],col)for col in g[:,1:4].T])+body.apply(T[:3,3])
    i,j=t.searchsorted(a),t.searchsorted(b)
    displacement=rgb[j].inv().apply(p[i]-p[j])
    baseline=np.linalg.norm(displacement,axis=1)
    target=displacement/np.maximum(1e-10,baseline[:,None])
    ok=(cnt>=20)&(baseline>=.1)
    f=np.diag(K)[:2]
    def rays(v):return np.c_[(v-K[:2,2])/f,np.ones(len(v))]
    raw=aggregate(coords,counts)
    rows=[];summary=[]
    for rotname,rot in [('gyro',gyro),('truth',rgb)]:
        x=(rot[j].inv()*rot[i])[ix].apply(rays(src))
        for weightname,weight in [('equal',np.ones(len(ix))),('spread',2/meta['uncertainty_px']**2)]:
            for name in ['latest','mean','median','first','medoid']:
                pred=estimate(x,rays(raw[name]),f,weight,ix,len(cnt))
                error=np.degrees(np.arccos(np.clip(abs(np.sum(pred*target,axis=1)),0,1)))
                if name=='latest':ref=error
                for m in np.flatnonzero(ok):
                    rows.append(dict(rotation=rotname,prior=weightname,method=name,source=a[m],target=b[m],N=cnt[m],length=baseline[m],axis_error=error[m]))
                for group,mask in [('all',ok),('short',ok&((b-a)<.37)),('other',ok&((b-a)>.37))]:
                    e=error[mask]
                    delta=ref[mask]-e
                    block=(b[mask]//2).astype(int)
                    num=np.bincount(block,weights=delta);den=np.bincount(block)
                    ii=np.random.default_rng(42).integers(len(den),size=(5000,len(den)))
                    lo,hi=np.percentile(num[ii].sum(1)/np.maximum(1,den[ii].sum(1)),[2.5,97.5])
                    summary.append(dict(rotation=rotname,prior=weightname,group=group,method=name,N=len(e),med=np.median(e),mean=e.mean(),
                        p95=np.percentile(e,95),wins=(delta>0).sum(),gain=delta.mean(),lo=lo,hi=hi))
    for file,r in [('direction',summary),('pairs',rows)]:
        with open(prefix+file+'.csv','w')as stream:
            out=csv.DictWriter(stream,r[0]);out.writeheader();out.writerows(r)
if __name__=='__main__':run();run('hold','hold_');run("inclusive","inclusive_")
