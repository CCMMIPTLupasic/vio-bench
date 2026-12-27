"""Diagnostic orthogonal projection in pixel space, using GT only for analysis."""
from location import labels,forests,save,np
from geometry import geometry
def split(y,jac):
    basis,s,_=np.linalg.svd(jac,full_matrices=False)
    q=basis[:,s>s[0]*1.e-8]
    common=q@(q.T@y)
    return common,y-common
def run():
    out=[];details=[]
    for n in forests:
        a=labels(n)
        jac,signed,v,_=geometry(n)
        gain,radius=np.load('fits/location.npz')[n]
        estimate=a['x']*gain/np.hypot(1.,a['d']/radius)
        post=signed-estimate
        for branch,mask in a['masks'].items():
            blocks=[]
            ids=np.flatnonzero(mask)
            for k in np.split(ids,np.flatnonzero(np.diff(a['frame'][ids]))+1):
                if len(k)<10:continue
                Y=np.column_stack([signed[k],post[k]])
                common,rest=split(Y,jac[k])
                z=np.array([np.sum(w*w,axis=0)for w in (Y,common,rest)])
                np.testing.assert_allclose(z[0],z[1]+z[2],atol=1e-8)
                blocks.append([len(k),*z.ravel()])
                details.append(dict(route=n,branch=branch,frame=a['frame'][k[0]],N=len(k),before=z[0,0],after=z[0,1],pose=z[1,0],pose_after=z[1,1]))
            cnt,*sums=np.sum(blocks,axis=0)
            for name,(u,vv)in zip(['total','pose','rest'],np.reshape(sums,(3,2))):
                out.append(dict(route=n,branch=branch,N=int(cnt),frames=len(blocks),mode=name,
                       rms=np.sqrt(u/cnt),corrected=np.sqrt(vv/cnt),fraction=u/sums[0],change=100*(np.sqrt(vv/u)-1),
                       share_of_reduction=(u-vv)/(sums[0]-sums[1])))
    save('modes',out);save('frame_modes',details)
if __name__=='__main__':run()
