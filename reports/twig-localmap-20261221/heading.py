"""Refine only the heading around nominal world vertical, leave camera centre fixed."""
from estimate_map import *
def refine(source,targets,guess,K,axis):
    X=source.points()
    if len(X)>1800:X=X[np.linspace(0,len(X)-1,1800,dtype=int)]
    T=guess.copy()
    # Twist of a rotation around T[:3,3] expressed in anchor coordinates.
    v=np.r_[axis,np.cross(T[:3,3],axis)]
    for _ in range(7):
        p=np.einsum("ij,kj->ik",X,T[:3,:3])+T[:3,3]
        H=b=ss=0.;count=0
        for grid,U in targets:
            J,e,w=correspond(p,grid,U,K)
            if not len(e):continue
            u=np.einsum('ij,j->i',J,v)
            H+=np.sum(u*u*w);b+=np.sum(u*e*w);count+=len(e)
            ss+=np.sum(w*e*e)
        if count<60 or H<1.e-8:return None
        step=-b/H
        if not np.isfinite(step) or abs(step)>.1:return None
        T[:3,:3]=Rotation.from_rotvec(step*axis).as_matrix()@T[:3,:3]
        if abs(step)<1.e-5:break
    return T,np.rad2deg(1./np.sqrt(H)),count,count/(len(X)*len(targets)),np.sqrt(ss/count)
def run(n):
    d=load(n);grids=load_grids(n);W=world_from_cam(d)
    rows=[]
    for i in range(2,len(W)-1):
        j=i+1
        targets=[(grids[q],inverse(W[q])@W[i]) for q in (i,i-1,i-2)]
        start=inverse(W[i])@W[j]
        fit=refine(grids[j],targets,start,d['K'],W[i,1,:3])
        if fit is None:
            count=0;overlap=0;cost=sd=np.nan
        else:
            T,sd,count,overlap,cost=fit
        rows.append(dict(route=n,hop=1,i=i,j=j,size=3,noise=0,count=count,overlap=overlap,cost=cost,sd=sd,**dict(zip(['qx','qy','qz','qw'],Rotation.from_matrix(T[:3,:3]).as_quat() if count else [np.nan]*4))))
    save('heading/'+n+'.csv',rows)
if __name__=='__main__':
    Path('heading').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(run,ROUTES))
    from judge import main
    main('heading')
