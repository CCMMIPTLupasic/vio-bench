"""Diagnostics only. Substitute reference motion or depth, never feed results to navigation."""
from evaluate import *
def projections(a,rho):
    s=a['s'];t=a['t'];K=a['K'];T=a['T'];g=a['gt'];clock=a['time']
    body=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(clock)
    gt=np.column_stack([np.interp(clock,g[:,0],v)for v in g[:,1:4].T])+body.apply(T[:3,3])
    cam=body*Rotation.from_matrix(T[:3,:3])
    f=np.diag(K)[:2];pp=K[:2,2]
    ray=np.c_[(a['src']-pp)/f,np.ones(len(s))]
    x=(cam[t].inv()*cam[s]).apply(ray)
    trans=cam[t].inv().apply(gt[s]-gt[t])
    X=x+trans*rho[:,None]
    p=X[:,:2]/np.maximum(.05,X[:,2:])*f+pp
    J=f*(trans[:,:2]*x[:,2:]-trans[:,2:]*x[:,:2])/(float(a['fxB'])*np.maximum(.05,X[:,2:])**2)
    return p,J,X[:,2]

def study(n):
    a,m,*_=setup(n)
    ids=a['id'];k=a['age'];d=a['rho']*float(a['fxB'])
    y,r=truth(n,a,'slerp');axis=truth(n,a,'slerp',axis=True)
    lidar=r*float(a['fxB'])
    ok,u,J,gap=geometry(a)
    gtproj,G,den=projections(a,a['rho'])
    exact=projections(a,r)[0]
    M=ok&(den>.1)
    q=float((ROOT/'first/scale.txt').read_text())
    cross,normal,valid=prior(a)
    normal=normal*valid[:,None]
    along=normal[:,::-1]*[-1,1]
    baseline=y-dot(axis,cross[:,None]*normal)
    outcomes=[];geometry_rows=[]
    def fit(H,res,kind):
        return track_filter(a,q,kind,(M,u,H,res))
    loc=fit(J,gap,'split')
    known_motion=fit(G,a['target']-gtproj,'split')
    known_both=fit(G,a['target']-exact,'drift')
    # For evaluation only, reproject the local estimate at reference source depth.
    K=a['K'];T=a['T']
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    ray=np.c_[(a['src']-K[:2,2])/np.diag(K)[:2],np.ones(len(k))]
    xz=(rot[a['t']].inv()*rot[a['s']]).apply(ray)[:,2]
    den0=a['depth'][:,5]
    den1=xz+(den0-xz)*r/np.maximum(a['rho'],1.e-10)
    offset=J*((lidar-d)*den0/np.maximum(.05,den1))[:,None]
    known_depth=fit(J,gap-np.where(M[:,None],offset,0.),'drift')
    keep=m&valid&np.isfinite(y)&(loc[:,5]>=2)
    for name,state in [('base',loc*0),('split',loc),('pose',known_motion),('depth',known_depth),('both',known_both)]:
        correction=dot(along,state[:,:2])*dot(axis,along)
        err=abs(baseline[keep]-correction[keep])
        outcomes.append(dict(route=n,method=name,N=keep.sum(),ids=len(np.unique(ids[keep])),median=np.median(err),mae=err.mean(),bad=(err>2).mean(),cost=np.mean(np.log1p(err**2))))
    indices=np.flatnonzero(m&M&(r>.025)&(r<1)&(loc[:,5]>=2))
    ii=indices[np.argsort(-k[indices])]
    _,last=np.unique(ids[ii],return_index=True)
    ii=ii[last]
    for key,H,state in [('local',J,loc),('pose',G,known_motion)]:
        # How much of the sensitivity to disparity remains after projecting out a linear pixel drift?
        def agg(v):return np.bincount(ids,weights=np.where(M,v,0.),minlength=len(a['points']))[ids[ii]]
        denom=agg(dot(H,H))
        overlap=(agg(H[:,0]*k)**2+agg(H[:,1]*k)**2)/agg(k**2)
        frac=1-overlap/np.maximum(denom,1.e-12)
        z=lambda shift:abs(lidar[ii]/np.maximum(.01,d[ii]+shift)-1)
        geometry_rows.append(dict(route=n,geometry=key,N=len(ii),remaining=np.median(frac),below10=np.mean(frac<.10),
            stereo_Z=np.median(z(0)),updated_Z=np.median(z(state[ii,3])),stereo_tail=np.mean(z(0)>.2),updated_tail=np.mean(z(state[ii,3])>.2)))
    return outcomes,geometry_rows
if __name__=='__main__':
    data=[study(n) for n in names]
    save('oracle',sum([x[0]for x in data],[]));save('geometry',sum([x[1]for x in data],[]))
