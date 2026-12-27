"""One physical ID, a shared disparity and local evidence from the previous observation."""
from shared import *
from concurrent.futures import ProcessPoolExecutor
splits=['first','second','test','confirm','fresh','fresh2']
def cases():
    return [(s,r.split(':')[0])for s in splits for r in (ROOT/s/'clips.txt').read_text().split()]
def field(a):
    # Only use other points at the same birth and target times. 16 nearest within 60 pixels.
    o,P,ix,nn=a['obs'],a['points'],a['ix'],a['nn']
    mid=o[ix,0].astype(int);near=o[nn,0].astype(int)
    valid=(nn>=0)&(P[near,3]>0)&(P[mid,None,3]>0)
    assert np.all((mid[:,None]!=near)[valid])
    assert np.all((P[mid,None,0]==P[near,0])[valid]) and np.all((o[nn,1]==o[ix,None,1])[valid])
    g=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    f=a['K'][0,0];c=a['K'][:2,2];z=P[mid,1:3]-c;other=P[near,1:3]-c
    same=(z[:,None]*other>=0)
    def predict(use):
        return model('depth',a,ix,np.where(use,nn,-1),g)
    baseline=a['depth']
    R=(g[a['t']].inv()*g[a['s']]).as_matrix()
    # Estimate the common translational flow direction field, using neighbour positions alone.
    # A perspective translation at ray (u,v) has direction (f tx - u tz, f ty - v tz).
    # Fit the 3D translation in the target frame with the same robust model as local.py.
    weights=np.zeros_like(nn,dtype=float)
    for begin in range(0,len(nn),1536):
        sl=slice(begin,begin+1536)
        rays=np.concatenate([np.concatenate([z[sl,None],other[sl]],axis=1)/f,np.ones((len(z[sl]),17,1))],axis=2)
        x=np.einsum('nij,nkj->nki',R[sl],rays)
        y=(o[nn[sl],2:4]-c)/f
        H=np.tile(np.eye(3)[:2],(len(z[sl]),16,1,1))
        H[:,:,:,2]=-y
        H*=P[near[sl],3,None,None]*f
        b=(y*x[:,1:,2:]-x[:,1:,:2])*f
        ok=valid[sl];w=ok.astype(float)
        for _ in range(3):
            M=np.einsum('nkip,nkiq,nk->npq',H,H,w)
            rhs=np.einsum('nkip,nki,nk->np',H,b,w)
            v=np.linalg.solve(M+np.eye(3)*1.e-8,rhs[:,:,None])[:,:,0]
            err=norm(np.einsum('nkil,nl->nki',H,v)-b)
            w=ok/(1+err**2)
        h=x[:,:,2:]*v[:,None,:2]-x[:,:,:2]*v[:,None,2:]
        magnitude=norm(h)
        d=h/np.maximum(1.e-9,magnitude[:,:,None])
        weights[sl]=dot(d[:,:1],d[:,1:])
    masks={'left_right':same[:,:,0], 'top_bottom':same[:,:,1], 'flow':weights>=0}
    original=np.where(valid,nn,-1)
    mix={key:np.any(valid&~u,axis=1) for key,u in masks.items()}
    depths={'local':baseline}
    for key,u in masks.items():
        depths[key]=predict(valid&u)
    return depths,mix,valid,weights
def shifts(a,m,depths,mix):
    values={};active={}
    for key,d in depths.items():
        e,axis,v=prior(dict(a,depth=d))
        values[key]=(e[:,None]*axis)[m]
        active[key]=v[m]
    values['off']=np.zeros_like(values['local']);active['off']=np.zeros(m.sum(),bool)
    # A split with too few neighbours falls back to the original local fit.
    for key in mix:
        values[key]=np.where(active[key][:,None],values[key],values['local'])
    return values,active
def task(args):
    s,n=args
    os.chdir(ROOT/s)
    a,m,i,j,ix,g,clock,gt=setup(n)
    d,mix,valid,weights=field(a);shifts0,ok=shifts(a,m,d,mix)
    np.savez_compressed(n+'-shifts',**shifts0)
    f=np.diag(a['K'])[:2];c=a['K'][:2,2]
    def rays(v):return np.c_[(v-c)/f,np.ones(len(v))]
    X=(g[j].inv()*g[i])[ix].apply(rays(a['src'][m]))
    y=a['target'][m];rho=a['rho'][m];w=curve()[a['age'][m]]
    init,_,_=solve(i,j,len(clock),ix,X,rays(y),g,rho,f,w)
    data=np.load('repeat/'+n+'.npz');np.testing.assert_array_equal(data['ix'],a['ix'])
    src=next(r for r in csv.DictReader(open(ROOT/'stereo_ape.csv')) if r['route']==n and r['series']==s)
    err=reference(a,'slerp')
    e0=err(a['target'])[m]
    I=np.full((len(a['points']),32),-1,int)
    I[a['id'],a['age']]=np.arange(len(a['id']))
    prev=I[a['id'][m],a['age'][m]-1]
    out=[];regions=[]
    for key in ['local','off','left_right','top_bottom','flow']:
        shift=shifts0[key]
        target=a['target'].copy();target[m]-=shift
        e=err(target)[m]
        if key=='local':el=e
        if key in mix:
            test=(prev>=0)&mix[key][prev]&ok['local']&np.isfinite(e)
            same=test&ok[key]
            for group,mask in [('crossed',test),('refit',same)]:
                if mask.any():
                    regions.append(dict(series=s,route=n,platform=src['platform'],strategy=key,group=group,N=mask.sum(),original=e0[mask].mean(),local=el[mask].mean(),split=e[mask].mean(),win=(e[mask]<el[mask]).mean()))
        q,info=joint(i,j,ix,X,rays(y-shift),g,rho,f,float(a['fxB']),w,init,a['id'][m],repeat=data['d'][m])
        delta=align(q,gt)-gt
        near=np.where(abs(clock[:,None]-clock[None,:]-2.04)<.001)
        if key=='local':np.testing.assert_allclose(rms(delta),float(src['repeat']),atol=1.e-6)
        out.append(dict(series=s,route=n,platform=src['platform'],mode=key,poses=len(clock),obs=len(y),valid=int(ok[key].sum()),ape=rms(delta),rpe=rms(delta[near[0]]-delta[near[1]]),**info))
        print(s,n,key,round(rms(delta),6),info['it'],flush=True)
        save(n+'-ablation',out)
    save(n+'-regions',regions)
    return out,regions
if __name__=='__main__':
    import sys
    tasks=cases()
    if sys.argv[1:]:tasks=[x for x in tasks if x[0] in sys.argv[1:]]
    with ProcessPoolExecutor(3)as pool:
        rows=list(pool.map(task,tasks))
    save('ablation',sum([a for a,b in rows],[]));save('regions',sum([b for a,b in rows],[]))
