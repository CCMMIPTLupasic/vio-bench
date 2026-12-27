from common import *
def signed(delta,u):
    return np.sum(delta*u,axis=1)
def evaluate(key,which):
    a,dep,mask=subset(key,which)
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    gt,st,unit,par,z,zs=projections(a,ix,i,j,rays,rgb,p,f,dep)
    ok=mask&(a['count']>=2)&(z>.1)&(zs>.1)&(par>1)&(gt>=0).all(1)&(gt<[640,400]).all(1)
    xy=predictions(a);lk=np.load('inputs/'+key+'-lk.npy')
    def along(X):return signed(X,unit)
    def across(X):return signed(X,unit[:,::-1]*[1,-1])
    d=along(st-gt)
    dr=a['rho']*FB-dep
    unique,idx=np.unique(a['meta']['point_id'][mask],return_index=True)
    b=dr[mask][idx]
    info=dict(key=key,quality=which,N=mask.sum(),sources=len(b),depth_mean=b.mean(),depth_med=np.median(b),depth_mae=abs(b).mean(),depth_p90=np.percentile(abs(b),90))
    samples=[]
    groups=[('all',ok),('short',ok&(a['age']<=3)),('long',ok&(a['age']>=6)),('match',ok&(abs(dr)<=.25)),('LK',ok&np.isfinite(lk[:,0]))]
    for group,q in groups:
        if q.sum()<20:continue
        for ref_name,r in [('lidar',gt)]+([('LK',lk)] if group=='LK' else []):
            for name,x in xy.items():
                err=along(x-r);lat=across(x-r)
                if name=='latest':old=err
                delta=abs(err[q])-abs(old[q])
                tt=t[j][ix][q]
                lo,hi=ci(delta,tt);el,eh=ci(err[q],tt)
                a1=err[q];d1=d[q]
                samples.append(dict(key=key,quality=which,group=group,ref=ref_name,tracker=name,N=q.sum(),points=len(np.unique(a['meta']['point_id'][q])),bias=a1.mean(),bias_lo=el,bias_hi=eh,med=np.median(a1),mae=abs(a1).mean(),medae=np.median(abs(a1)),p90=np.percentile(abs(a1),90),mae_delta=delta.mean(),lo=lo,hi=hi,lateral=abs(lat[q]).mean(),d_bias=d1.mean(),d_mae=abs(d1).mean(),total_mae=abs(a1-d1).mean(),neg=np.mean(a1<0),fraction=np.median(a1/par[q])))
    return samples,info
if __name__=='__main__':
    rows=[];stats=[]
    for key in ['pathA','pathB']:
        for which in ['patch','center','stable','sync','pooled']:
            v,info=evaluate(key,which);rows+=v;stats.append(info)
            print(key,which,info['sources'],v[0]['N'],*[round(q[k],3) for q in v[:2]for k in ('bias','med','mae','fraction')],round(v[0]['d_bias'],3),round(info['depth_med'],3))
    save('residual',rows);save('depth',stats)
