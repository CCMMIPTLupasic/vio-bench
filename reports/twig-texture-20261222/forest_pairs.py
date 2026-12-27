from grove import *
def compare(n):
    z=np.load('inputs/'+n+'.npz')
    # Estimate excess similarity within the same frame. Same scalar error sign, not optical flow direction.
    x=z['xy'];y=z['signed'];frame=z['frame'];mask=z['mask'];J=z['J']
    out=[]; rng=np.random.default_rng(42)
    for group,sel in [('all',np.ones(len(frame),bool)),('support',mask)]:
        ids=np.flatnonzero(sel);m=[]
        for k in np.split(ids,np.flatnonzero(np.diff(frame[ids]))+1):
            if len(k)<10:continue
            i,j=np.triu_indices(len(k),1)
            near=pdist(x[k])<=25.
            if not near.any():continue
            b=y[k];q,s,_=np.linalg.svd(J[k],full_matrices=False)
            Q=q[:,s>s[0]*1.e-8]
            def residual(v):
                return v-np.einsum("ni,ij->nj",Q,np.einsum("ni,nj->ij",Q,v))
            r=residual(b[:,None])[:,0]
            assert np.isfinite(r).all()
            v=[frame[k[0]],near.sum()]
            for a in (b,r):
                same=np.sign(a[i])==np.sign(a[j])
                v.extend([same[near].sum(),same.mean()*near.sum()])
            if group=='support':
                # Null with independent random signs and the same projection, corrected for leverage.
                scale=np.abs(r)/np.sqrt(np.maximum(1e-6,1-(Q**2).sum(1)))
                signs=rng.choice([-1.,1.],size=(len(r),128))
                sim=residual(scale[:,None]*signs)>0
                paired=(sim[i]==sim[j])
                v.extend([paired[near].sum()/128,paired.mean()*near.sum()])
            m.append(v)
        m=np.array(m)
        for a,name in [(2,'raw'),(4,'after_pose_projection')]+([(6,'independent_projected')] if group=='support' else []):
            blocks=m[:,0].astype(int)//50
            num=np.bincount(blocks,weights=m[:,a]-m[:,a+1])
            den=np.bincount(blocks,weights=m[:,1])
            idx=np.random.default_rng(42).integers(len(den),size=(3000,len(den)))
            lo,hi=np.percentile(num[idx].sum(1)/np.maximum(den[idx].sum(1),1),[2.5,97.5])
            out.append(dict(route=n,group=group,measure=name,frames=len(m),pairs=int(den.sum()),local=m[:,a].sum()/den.sum(),within_frame=m[:,a+1].sum()/den.sum(),delta=num.sum()/den.sum(),lo=lo,hi=hi))
    return out
if __name__=='__main__':save('forest_pairs',[r for n in ('m3ed','ponds','sand')for r in compare(n)])
