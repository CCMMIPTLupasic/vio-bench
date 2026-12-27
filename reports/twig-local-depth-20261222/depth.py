"""Predict source disparity from the centre bearing track and motion fitted to other tracks."""
from local import *
from stats import save
def inputs(n):
    a=dict(np.load('inputs/'+n+'.npz'))
    a['gyro']=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(a['T'][:3,:3])
    return a
def label(n,a):
    d=np.load('inputs/'+n+'_lidar.npz');D=d['patch'].astype(float)
    stable=((D>0).sum(1)>=5)&(D.max(1)<1.1*np.where(D>0,D,np.inf).min(1))
    rho=np.zeros(len(a['points']))
    rho[d['ids'][stable]]=np.nanmedian(np.where(D[stable]>0,D[stable],np.nan),axis=1)
    return np.where((rho>.025)&(rho<1),rho,np.nan)
def supports(a):
    p=a['points'];o=a['obs']
    ix,nn,_=neighbors(p,o)
    pt=p[o[:,0].astype(int)]
    key=pt[:,0]*100+o[:,1]
    near=np.where((nn>=0)&(pt[nn,3]>0),nn,-1)
    counts=(near>=0).sum(1)
    whole=np.full((len(ix),100),-1,dtype=int)
    far=np.full_like(nn,-1)
    order=np.argsort(key,kind='stable')
    rank=np.full(len(o),-1);rank[ix]=np.arange(len(ix))
    rng=np.random.default_rng(42)
    for group in np.split(order,np.where(np.diff(key[order]))[0]+1):
        pool=group[pt[group,3]>0]
        row=rank[group];row=row[row>=0]
        main=pool[pt[pool,4]>0]
        whole[row,:len(main)]=np.where(ix[row,None]==main,-1,main)
        row=row[counts[row]>=5]
        if len(pool)<5 or len(row)==0:continue
        good=norm(pt[ix[row],None,1:3]-pt[None,pool,1:3])>60
        choice=np.argsort(np.where(good,rng.random(good.shape),np.inf),axis=1)[:,:16]
        far[row,:choice.shape[1]]=np.where((good.sum(1)>=counts[row])[:,None]&(np.arange(choice.shape[1])<counts[row,None]),pool[choice],-1)
    return ix,dict(near=near,whole=whole,far=far)

def triangulate(a,ix,nn):
    p=a['points'];o=a['obs'];gyro=a['gyro'];K=a['K']
    f=K[0,0];pp=K[:2,2];fxB=float(a['fxB'])
    P=p[o[:,0].astype(int)]
    good=nn>=0
    use=np.flatnonzero(good.sum(1)>=5)
    alpha=np.zeros(len(ix));beta=np.zeros(len(ix));info=np.zeros(len(ix))
    for start in range(0,len(use),1024):
        u=use[start:start+1024];mid=ix[u];adj=nn[u]
        x=P[adj,1:3];y=o[adj,2:4];cent=P[mid,1:3]
        s=P[mid,0].astype(int);t=o[mid,1].astype(int)
        R=(gyro[t].inv()*gyro[s]).as_matrix()
        # Centre disparity deliberately absent from the motion fit.
        geo=(R,np.c_[np.zeros(len(u)),P[adj,3]],np.concatenate([cent[:,None],x],axis=1),f,pp)
        v,scatter,M=solve_local('depth',x-cent[:,None],y,good[u],cent,geo)
        xr=np.einsum('nij,nj->ni',R,np.c_[(cent-pp)/f,np.ones(len(u))])
        yr=(o[mid,2:4]-pp)/f
        # r = b - h * d, d in disparity pixels.
        b=f*(yr*xr[:,2:]-xr[:,:2])
        h=f*(v[:,:2]-yr*v[:,2:])/fxB
        # Downweight poor agreement of the support tracks; no central depth or reference.
        alpha[u]=dot(h,h);beta[u]=dot(h,b)
        info[u]=1/(1+scatter**2)
    return alpha,beta,info
def combine(a,ix,coef,mask=None,sigma=.5):
    aa,bb,weight=coef
    if mask is not None:weight=weight*mask
    k=len(a['points']);ids=a['obs'][ix,0].astype(int)
    def agg(v):return np.bincount(ids,weights=v,minlength=k)
    A=agg(aa*weight);B=agg(bb*weight)
    prior=a['points'][:,3]*float(a['fxB'])
    precision=(prior>0).astype(float)/sigma**2
    raw=np.divide(B,A,out=np.full(k,np.nan),where=A>1e-10)
    mixed=(B+precision*prior)/np.maximum(1e-10,A+precision)
    return dict(raw=raw,fused=mixed,stereo=prior,A=A,count=agg(weight>0))
def score(n):
    a=inputs(n);ref=label(n,a)*float(a['fxB']);ix,support=supports(a)
    coef={k:triangulate(a,ix,v)for k,v in support.items()}
    est=combine(a,ix,coef['near'])
    data=dict(ref=ref,**est)
    for k in ('whole','far'):
        mask=(coef[k][2]>0)&(coef['near'][2]>0)
        for group in (k,'near'):
            out=combine(a,ix,coef[group],mask)
            for field in ('raw','fused','A'):
                data[k+'_'+group+'_'+field]=out[field]
    ids=a['obs'][ix,0].astype(int)
    for s in (.25,1.):
        data['fused'+str(s)]=combine(a,ix,coef['near'],sigma=s)['fused']
    for age in (1,3,6,9):
        mask=(a['obs'][ix,1]-a['points'][ids,0])<=age
        out=combine(a,ix,coef['near'],mask)
        for field in ('raw','fused','A'):data[field+str(age)]=out[field]
    data['has_track']=np.bincount(ids,minlength=len(ref))>0
    data['route']=np.full(len(ref),n)
    print(n,((est['A']>0)&np.isfinite(ref)).sum(),flush=True)
    return data
def stats(d):
    rows=[]
    for group in ('all','car','spot',*names):
        spot=np.char.startswith(d['route'],'spot')
        q=dict(all=np.ones(len(spot),bool),car=~spot,spot=spot).get(group,d['route']==group)
        common=q&np.isfinite(d['ref'])&d['has_track']
        stereo=d['stereo']>0
        base=common&stereo
        valid=base&(d['A']>1e-10)
        def record(sample,m,fields):
            for method in fields:
                r=d['ref'][m];v=d[method][m]
                if not len(v):continue
                ok=np.isfinite(v)&(v>0)
                rel=np.where(ok,abs(r/np.maximum(v,1.e-12)-1),np.inf)
                baseline=abs(r/np.maximum(d['stereo'][m],1.e-12)-1)
                rows.append(dict(group=group,sample=sample,method=method,N=m.sum(),available=base.sum()if sample!='missing' else (common&~stereo).sum(),
                    positive=ok.sum(),median_rel=np.median(rel),q90_rel=np.sort(rel)[int(.90*(len(rel)-1))],within10=(rel<=.1).mean(),
                    within20=(rel<=.2).mean(),improved=(rel<baseline-1e-9).mean()if sample!='missing' else np.nan,
                    mae_disp=abs(v-r).mean(),med_disp=np.median(abs(v-r))))
        record('paired',valid,['stereo','raw','fused','fused0.25','fused1.0'])
        record('missing',common&~stereo&(d['A']>1e-10),['raw'])
        for k in ('far','whole'):
            record(k,base&(d[k+'_near_A']>1e-10)&(d[k+'_'+k+'_A']>1e-10),['stereo',k+'_near_raw',k+'_'+k+'_raw',k+'_near_fused',k+'_'+k+'_fused'])
        mask=valid&(d['A1']>1e-10)&(d['count']>=3)
        record('time',mask,['stereo','raw1','raw3','raw6','raw9','fused1','fused3','fused6','fused9'])
    save('metrics',rows)
if __name__=='__main__':
    xs=[score(n) for n in names]
    data={k:np.concatenate([x[k]for x in xs])for k in xs[0]}
    np.savez_compressed('points',**data)
    stats(data)
