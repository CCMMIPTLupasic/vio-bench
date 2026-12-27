"""Reproduce the two reported configurations and ablate their local correction."""
from shared import *
from batch import splits,launch,ThreadPoolExecutor

def sparse_predictions(a):
    p=a['points'];o=a['obs']
    selected=np.flatnonzero(p[o[:,0].astype(int),4]>0)
    np.testing.assert_array_equal(selected,a['ix'])
    # Rebuild the 16-neighbour list on original queries only, before truncation.
    points=p[p[:,4]>0]
    lookup=np.cumsum(p[:,4]>0)-1
    obs=o[selected].copy()
    obs[:,0]=lookup[obs[:,0].astype(int)]
    main,nn,_=neighbors(points,obs)
    np.testing.assert_array_equal(main,np.arange(len(selected)))
    original=np.where(nn>=0,selected[nn],-1)
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    return model('depth',a,selected,original,rot)

def solve_case(n):
    a,mask,i,j,ix,gyro,clock,gt=setup(n)
    K=a['K'];f=np.diag(K)[:2];pp=K[:2,2]
    def rays(v):return np.c_[(v-pp)/f,np.ones(len(v))]
    x=(gyro[j].inv()*gyro[i])[ix].apply(rays(a['src'][mask]))
    y=a['target'][mask];rho=a['rho'][mask]
    w=curve()[a['age'][mask]]
    init,_,_=solve(i,j,len(clock),ix,x,rays(y),gyro,rho,f,w)
    data=np.load('repeat/'+n+'.npz')
    np.testing.assert_array_equal(data['ix'],a['ix'])
    previous=next(row for row in csv.DictReader(open(ROOT/'stereo_ape.csv')) if row['series']==Path.cwd().name and row['route']==n)
    assert len(clock)==int(previous['frames'])
    rows=[]
    for local in ['all','off','seeds']:
        shift=np.zeros_like(y)
        if local!='off':
            b=a if local=='all' else dict(a,depth=sparse_predictions(a))
            cross,normal,valid=prior(b)
            shift=(cross[:,None]*normal)[mask]
        for depth in ['base','repeat']:
            z=rays(y-shift)
            q,info=joint(i,j,ix,x,z,gyro,rho,f,float(a['fxB']),w,init,a['id'][mask],repeat=data['d'][mask] if depth=='repeat' else None)
            ape=rms(align(q,gt)-gt)
            if local=='all':np.testing.assert_allclose(ape,float(previous[depth]),atol=1.e-6)
            assert np.isfinite(ape) and info['step']<1.e-5
            rows.append(dict(series=Path.cwd().name,route=n,frames=len(clock),depth=depth,neighbors=local,ape=ape,observations=len(y),shifted=int((norm(shift)>1.e-8).sum()),mean_px=norm(shift).mean(),steps=info['it']))
            print(n,depth,local,ape,flush=True)
    return rows

if __name__=='__main__':
    if Path.cwd()==ROOT:
        with ThreadPoolExecutor(max_workers=3)as pool:
            list(pool.map(launch,[(s,'neighborhood')for s in splits+['fresh','fresh2']]))
    else:
        results=[]
        for line in Path('clips.txt').read_text().split():
            results+=solve_case(line.split(':')[0])
            save('neighborhood',results)
