from estimate_map import *
def build(n):
    d=load(n);engine=stereo();B=Builder(d['K'],(400,640))
    out=[]
    for i in np.arange(0,len(d['t']),2):
        a,b=[cv2.imread(str(ROOT/n/f'{i:05d}-{j}.png'),0) for j in [0,1]]
        out.append(B.build(stereo_z(engine,a,b,d['fb'])).grid)
    np.savez_compressed('short/'+n+'.npz',grids=np.stack(out))
    print('short maps',n,len(out),flush=True)
def score(n):
    d=load(n);d['idx']=np.arange(0,len(d['t']),2)
    grids=[Surface(4,g)for g in np.load('short/'+n+'.npz')['grids']]
    W=world_from_cam(d)
    rows=[]
    for gap in (1,2,4):
        for i in range(8,len(W)-gap,4):
            j=i+gap
            targets=[(grids[q],inverse(W[q])@W[i]) for q in (i,i-1,i-2)]
            start=inverse(W[i])@W[j]
            for size,noise in [(1,0),(3,0)]+([(3,-1),(3,1)] if i%16==8 else []):
                guess=start@delta(np.array([0,np.deg2rad(noise),0,0,0,0]))
                fit=register(grids[j],targets[:size],guess,d['K'])
                if fit is None:
                    T=None;count=0;overlap=0;cost=sd=np.nan
                else:
                    T,P,count,overlap,cost=fit
                    sd=np.rad2deg(np.sqrt(max(P[1,1],0)))
                rows.append(dict(route=n,hop=gap,i=i,j=j,size=size,noise=noise,count=count,overlap=overlap,cost=cost,sd=sd,**dict(zip(['qx','qy','qz','qw'],Rotation.from_matrix(T[:3,:3]).as_quat() if count else [np.nan]*4))))
        print(n,gap,len(rows),flush=True)
    save('short/'+n+'.csv',rows)
if __name__=='__main__':
    Path('short').mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=3)as pool:
        list(pool.map(build,ROUTES))
        list(pool.map(score,ROUTES))
