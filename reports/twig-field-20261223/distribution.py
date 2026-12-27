"""Empirical per-observation and per-neighbourhood errors. Poses used only for evaluation."""
from spatial import *
RADII=[20,40,60,100]
def transverse_gt(a,source,s,t):
    g=a['gt'];time=a['time'];T=a['T'];K=a['K']
    body=Slerp(g[:,0],Rotation.from_quat(g[:,4:]))(time)
    p=np.column_stack([np.interp(time,g[:,0],x)for x in g[:,1:4].T])+body.apply(T[:3,3])
    cam=body*Rotation.from_matrix(T[:3,:3])
    f=np.diag(K)[:2];c=K[:2,2]
    ray=np.c_[(source-c)/f,np.ones(len(s))]
    x=(cam[t].inv()*cam[s]).apply(ray);v=cam[t].inv().apply(p[s]-p[t])
    b=x[:,:2]/np.maximum(.05,x[:,2:])*f+c
    h=(v[:,:2]*x[:,2:]-v[:,2:]*x[:,:2])*f
    ok=(norm(v)>.02)&(norm(h)>1.e-7)&(x[:,2]>.1)
    normal=h[:,::-1]*[1,-1]/np.maximum(1.e-10,norm(h)[:,None])
    return lambda y:np.where(ok,dot(y-b,normal),np.nan)
def task(args):
    series,n=args;os.chdir(ROOT/series)
    a,m,*_=setup(n)
    P=a['points'];o=a['obs'];ix=a['ix']
    pt=o[:,0].astype(int);s=P[pt,0].astype(int);t=o[:,1].astype(int)
    g=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    err=transverse_gt(a,a['src'],a['s'],a['t'])
    all_errors=transverse_gt(a,P[pt,1:3],s,t)(o[:,2:4])
    raw=err(a['target'])
    np.testing.assert_allclose(raw,all_errors[ix],atol=1.e-6)
    np.testing.assert_allclose(abs(raw),reference(a,'slerp')(a['target']),atol=1.e-6)
    ix2,nn,_=neighbors(P,o,radius=100);np.testing.assert_array_equal(ix,ix2)
    distance=norm(a['src'][:,None]-P[pt[nn],1:3])
    use=m&np.isfinite(raw)
    c=a['K'][:2,2]
    lookup=np.full((len(P),32),-1,int);lookup[a['id'],a['age']]=np.arange(len(ix))
    prev=lookup[a['id'],a['age']-1]
    result=dict(age=a['age'],id=a['id'],s=a['s'],t=a['t'],x=a['src'][:,0]-c[0],y=a['src'][:,1]-c[1],target_x=a['target'][:,0]-c[0],target_y=a['target'][:,1]-c[1],raw=raw)
    for radius in RADII:
        adj=np.where((nn>=0)&(distance<=radius),nn,-1)
        if radius==60:np.testing.assert_array_equal(adj,a['nn'])
        pred=a['depth'] if radius==60 else model('depth',a,ix,adj,g)
        usable=(adj>=0)&(P[pt[adj],3]>0)
        assert not np.any((pt[adj]==a['id'][:,None])&usable)
        count=usable.sum(1)
        shifted,N,valid=prior(dict(a,depth=pred))
        forecast=err(a['target']-shifted[:,None]*N)
        ref=np.where(usable,all_errors[adj],np.nan)
        ok=np.isfinite(pred[:,0])&np.isfinite(raw)&(np.isfinite(ref).sum(1)>=5)
        med=np.full(len(ix),np.nan);mad=med.copy();tail=med.copy()
        med[ok]=np.nanmedian(ref[ok],axis=1)
        mad[ok]=np.nanmedian(abs(ref[ok]-med[ok,None]),axis=1)
        tail[ok]=np.nanmean(np.where(np.isfinite(ref[ok]),abs(ref[ok])>2,np.nan),axis=1)
        mixedx=np.any(usable&((P[pt[adj],1]-c[0])*result['x'][:,None]<0),axis=1)
        mixedy=np.any(usable&((P[pt[adj],2]-c[1])*result['y'][:,None]<0),axis=1)
        for key,v in dict(pred=err(pred[:,:2]),count=count,forecast=np.where(valid,forecast,np.nan),gap=norm(a['target']-pred[:,:2]),med=med,mad=mad,tail=tail,mixedx=mixedx,mixedy=mixedy).items():
            result[key+str(radius)]=v
    np.savez_compressed(n+'-dist',**{k:v[use]for k,v in result.items()})
    print(series,n,use.sum(),*[np.isfinite(result['pred'+str(r)][use]).sum() for r in RADII],flush=True)

def load_cases(group):
    parts=[]
    for num,(s,n) in enumerate(cases()):
        typ='spot' if n.startswith('spot')else 'car'
        if group not in (typ,n,'all'):continue
        d=dict(np.load(ROOT/s/(n+'-dist.npz')))
        d['clip']=np.full(len(d['raw']),num)
        d['track']=d['id']+num*1000000
        parts.append(d)
    return {k:np.concatenate([a[k]for a in parts]) for k in parts[0]}
def compare_dist(group):
    d=load_cases(group);raw=d['raw'];rows=[]
    def add(key,part,metric,values,mask):
        q=mask&np.isfinite(values);v=values[q]
        if not len(v):return
        pct=np.percentile(abs(v),[25,50,75,90,95,99])
        rows.append(dict(group=group,family=key,part=part,metric=metric,N=len(v),available=int(mask.sum()),coverage=q.sum()/mask.sum(),signed_median=np.median(v),mean_abs=np.mean(abs(v)),**dict(zip(['p25','p50','p75','p90','p95','p99'],pct)),over1=np.mean(abs(v)>1),over2=np.mean(abs(v)>2),over5=np.mean(abs(v)>5)))
    every=np.ones(len(raw),bool)
    for key in ['pred','gap','forecast','mad','med']:
        common=np.logical_and.reduce([np.isfinite(d[key+str(r)]) for r in RADII[1:]])
        for r in RADII:
            add('radius',r,key,d[key+str(r)],every)
            if r>=40:
                add('common',r,key,d[key+str(r)],common)
        add('common','original','raw_'+key,raw,common)
    age=d['age']
    ids,inv=np.unique(d['track'],return_inverse=True)
    age_mask=np.zeros(len(ids),int)
    np.bitwise_or.at(age_mask,inv.ravel(),np.left_shift(1,age.astype(int)))
    complete=age_mask[inv.ravel()]==1022
    for key,mask in [('age',every),('complete',complete)]:
        for i,j in [(1,2),(3,5),(6,9)]:
            use=mask&(age>=i)&(age<=j)
            for name in ['raw','pred60','gap60','forecast60','mad60']:
                add(key,str(i)+'-'+str(j),name,d[name],use)
    for part,mask in dict(left=d['x']<0,right=d['x']>=0,top=d['y']<0,bottom=d['y']>=0,
        centre=(abs(d['x'])<60)&(abs(d['y'])<60),outer=(abs(d['x'])>=200)|(abs(d['y'])>=140),
        mix_x=d['mixedx60'],mix_y=d['mixedy60'],same=~(d['mixedx60']|d['mixedy60'])).items():
        for name in ['raw','pred60','gap60','mad60','med60']:
            add('position',part,name,d[name],mask&np.isfinite(d['pred60']))
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:list(pool.map(task,cases()))
    save('distributions',sum([compare_dist(p) for p in ['car','spot']+list(names)],[]))
