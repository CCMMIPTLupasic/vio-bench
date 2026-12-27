"""Matched CT3 and KLT observations. All residuals are in rectified pixels."""
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr,rankdata
from axes import geometry
from stats import save
routes=dict(sand='Sand',ponds='Ponds Short',long='Ponds Long',m3ed='Tree Tunnel',spot_easy='Spot Easy',spot_hard='Spot Hard')
def norm(v):return np.linalg.norm(v,axis=-1)
def dot(a,b):return (a*b).sum(-1)
def make(n,lidar=True):
    a=dict(np.load('inputs/'+n+'.npz'));m=a['meta']
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    x=(rgb[j].inv()*rgb[i])[ix].apply(rays(a['src']))
    motion=rgb[j].inv().apply(p[i]-p[j])[ix]
    z=x[:,2:];foc=a['K'][:2,2]
    base=x[:,:2]/z*f+foc
    h=(motion[:,:2]*z-motion[:,2:]*x[:,:2])*f
    u=h/norm(h)[:,None]
    normal=u[:,::-1]*[1,-1]
    assert np.all((norm(motion)>.02)&(norm(h)>1e-8)&(z[:,0]>0))
    ct=a['coords'][:,0];last=a['coords'][np.arange(len(ct)),a['count']-1];lk=a['lk'];gap=lk-ct
    cross=lambda v:dot(v-base,normal)
    result=dict(route=np.full(len(ct),n),id=m['point_id'].astype(int),s=m['source'].astype(int),t=m['target'].astype(int),
        age=(m['target']-m['source']).astype(int),fb=a['fb'],dy=gap[:,1],dx=gap[:,0],d=norm(gap),dc=dot(gap,normal),da=dot(gap,u),
        co=cross(ct),last=cross(last),lk=cross(lk),avg=cross((ct+lk)/2),dlast=norm(lk-last))
    assert np.all(np.isfinite(result['lk'])==np.isfinite(result['fb']))
    if lidar:
        d=np.load('inputs/'+n+'-depth.npz');D=d['patches'].astype(float);count=(D>0).sum(-1)
        lo=np.where(D>0,D,np.inf).min(-1)
        support=(count>=5)&(D.max(-1)<1.10*lo)
        ind=np.stack([8-(count-1)//2,8-count//2],axis=-1)
        rho=np.take_along_axis(np.sort(D,axis=-1),np.minimum(ind,8),axis=-1).mean(-1)
        X=x+motion*rho[:,None]
        ref=X[:,:2]/np.maximum(.1,X[:,2:])*f+foc
        ok=support&(rho>1/40)&(rho<1)&(X[:,2]>.1)&(ref>=0).all(1)&(ref<[640,400]).all(1)
        result.update(ld=ok,lag=d['dt'],par=dot(ref-base,u))
        for name,xy in [('co',ct),('lk',lk),('avg',(ct+lk)/2),('last',last)]:
            result[name+'_along']=np.where(ok,dot(xy-ref,u),np.nan)
            result[name+'_epe']=np.where(ok,norm(xy-ref),np.nan)
    return result
def load_all(lidar=True):
    seq=[make(n,lidar)for n in routes]
    return {k:np.concatenate([v[k]for v in seq])for k in seq[0]}
def stats(r):
    y=abs(r);qs=np.percentile(y,[25,50,68,75,90,95,99,99.9])
    return dict(mean=r.mean(),median=np.median(r),std=r.std(),mae=y.mean(),rmse=np.sqrt(np.mean(r*r)),
        **dict(zip(['q25','q50','q68','q75','q90','q95','q99','q999'],qs)),maximum=y.max(),
        **{'gt'+str(k):np.mean(y>k)for k in (1,2,3,5,10,20)})
def auc(score,out):
    pos=int(out.sum());neg=len(out)-pos
    if not pos or not neg:return np.nan
    return (rankdata(score)[out].sum()-pos*(pos+1)/2)/(pos*neg)
def dependence(c,l,d):
    both=(abs(c)>2)&(abs(l)>2)
    return dict(pearson=np.corrcoef(c,l)[0,1],spearman=spearmanr(c,l).statistic,cov=np.cov(c,l,ddof=0)[0,1],
        signs=np.mean(c*l>0),klt_wins=np.mean(abs(l)<abs(c)),joint2=both.mean(),joint2_same=np.mean(both&(c*l>0)),
        independent2=np.mean(abs(c)>2)*np.mean(abs(l)>2),both_small=np.mean(np.maximum(abs(c),abs(l))<=1),
        oracle_mae=np.mean(np.minimum(abs(c),abs(l))),auc_ct=auc(d,abs(c)>2),auc_klt=auc(d,abs(l)>2),
        auc_any=auc(d,np.maximum(abs(c),abs(l))>2),auc_avg=auc(d,abs(.5*(c+l))>2))
def analyze(lidar=True):
    a=load_all(lidar)
    np.savez_compressed('pairs',**a)
    valid=np.isfinite(a['lk']);passed=a['fb']<.5
    cuts={'both':valid,'pass':passed,'fail':valid&~passed,'ct_visible':np.ones(len(valid),bool)}
    if lidar:cuts.update(lidar=a['ld']&passed,lidar_all=a['ld']&valid,lidar_sync=a['ld']&passed&(abs(a['lag'])<.010))
    records=[];joint=[];bins=[];ages=[];coverage=[]
    edges=[0,.5,1,2,3,5,10,np.inf]
    spot=np.isin(a['route'],['spot_easy','spot_hard'])
    for n in ('all','car','spot',*routes):
        mask={'all':np.ones(len(valid),bool),'car':~spot,'spot':spot}.get(n,a['route']==n)
        coverage.append(dict(route=n,visible=mask.sum(),available=(mask&valid).sum(),passed=(mask&passed).sum(),fraction=(mask&passed).sum()/mask.sum(),tracks=sum(len(np.unique(a['id'][mask&passed&(a['route']==k)]))for k in routes)))
        for key,m in cuts.items():
            idx=mask&m
            if idx.sum()<2:continue
            meta=dict(route=n,sample=key,N=idx.sum())
            fields=['co','last']if key=='ct_visible'else ['co','last','lk','avg','d','dx','dy','da','dc','dlast']
            if 'lidar' in key:fields+=[k+'_'+v for k in ('co','lk','avg','last')for v in ('along','epe')]
            for field in fields:
                records.append(dict(**meta,field=field,**stats(a[field][idx])))
            if key=='ct_visible':continue
            c,l,d=[a[k][idx] for k in ('co','lk','d')]
            joint.append(dict(**meta,**dependence(c,l,d)))
            if key not in ('both','pass','lidar'):continue
            for lo,hi in [*zip(edges,edges[1:]),(0,1),(3,np.inf)]:
                q=(d>=lo)&(d<hi)
                if not q.any():continue
                C=c[q];L=l[q];A=abs(C+L)*.5
                bins.append(dict(route=n,sample=key,lo=lo,hi=hi,N=q.sum(),ct=np.mean(abs(C)),lk=np.mean(abs(L)),avg=A.mean(),
                     p95=np.percentile(A,95),ct2=np.mean(abs(C)>2),lk2=np.mean(abs(L)>2),avg2=np.mean(A>2),
                     any2=np.mean(np.maximum(abs(C),abs(L))>2),both2=np.mean(np.minimum(abs(C),abs(L))>2),
                     klt_wins=np.mean(abs(L)<abs(C))))
            for age in range(1,10):
                q=a['age'][idx]==age
                if not q.any():continue
                ages.append(dict(route=n,sample=key,age=age,N=q.sum(),median=np.median(d[q]),p95=np.percentile(d[q],95),ct=np.mean(abs(c[q])),lk=np.mean(abs(l[q])),avg=np.mean(abs(c[q]+l[q])/2)))
    for file,items in [('distribution',records),('dependence',joint),('gap_bins',bins),('by_age',ages),('coverage',coverage)]:save(file,items)
if __name__=='__main__':analyze()
