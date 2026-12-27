from build import *
HOPS=[1,3,5,10]
def world_from_cam(d):
    p=d['pre']
    x=np.tile(np.eye(4),(len(p),1,1))
    x[:,:3,3]=p[:,1:4];x[:,:3,:3]=Rotation.from_quat(p[:,4:]).as_matrix()
    return (x@d['T'])[d['idx']]
def load_grids(n):
    return [Surface(4,g)for g in np.load('maps/'+n+'.npz')['grids']]
def job(n):
    d=load(n);grids=load_grids(n);W=world_from_cam(d)
    rows=[]
    for gap in HOPS:
        for i in range(2,len(W)-gap):
            j=i+gap
            targets=[(grids[q],inverse(W[q])@W[i]) for q in (i,i-1,i-2)]
            start=inverse(W[i])@W[j]
            for size,noise in [(1,0),(3,0)]+([(3,-1),(3,1)] if i%4==2 else []):
                guess=start@delta(np.array([0,np.deg2rad(noise),0,0,0,0]))
                fit=register(grids[j],targets[:size],guess,d['K'])
                if fit is None:
                    T=np.full((4,4),np.nan);count=0;overlap=0;cost=sd=np.nan
                else:
                    T,P,count,overlap,cost=fit
                    sd=np.rad2deg(np.sqrt(max(P[1,1],0)))
                rows.append(dict(route=n,hop=gap,i=i,j=j,size=size,noise=noise,count=count,overlap=overlap,cost=cost,sd=sd,**dict(zip(['qx','qy','qz','qw'],Rotation.from_matrix(T[:3,:3]).as_quat() if count else [np.nan]*4))))
        print(n,gap,len(rows),flush=True)
    save('scores/'+n+'.csv',rows)
if __name__=='__main__':
    Path('scores').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:list(pool.map(job,ROUTES))
