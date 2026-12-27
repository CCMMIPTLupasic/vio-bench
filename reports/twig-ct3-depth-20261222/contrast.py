from residual import *
def compare(key):
    a,dep,mask=subset(key,'patch')
    ix,i,j,t,rays,gyro,rgb,p,_,_,f=geometry(a)
    gt,st,unit,par,z,zs=projections(a,ix,i,j,rays,rgb,p,f,dep)
    valid=(a['count']>=2)&(norm(p[i]-p[j])[ix]>.1)
    ok=mask&valid&(z>.1)&(zs>.1)&(par>1)&(gt>=0).all(1)&(gt<[640,400]).all(1)
    x=(rgb[j].inv()*rgb[i])[ix].apply(rays(a['src']))
    motion=rgb[j].inv().apply(p[i]-p[j])[ix]
    h=motion[:,:2]*x[:,2:]-motion[:,2:]*x[:,:2]
    u=h/np.maximum(norm(h)[:,None],1.e-10)
    np.testing.assert_allclose(u[ok],unit[ok],atol=1.e-8)
    data=np.load('inputs/'+key+'-independent.npz');lk=data['xy']
    preds=predictions(a);preds['KLT']=lk;preds['stereo']=st
    rows=[]
    for group,ind in [('fb',np.isfinite(lk[:,0])),('ncc80',data['quality']>.8),('ncc90',data['quality']>.9),('ncc95',data['quality']>.95)]:
        for name,keep,ref in [('LiDAR',ok&ind,gt),('KLT',valid&ind,lk),('overlap',ok&ind,lk),('KLT_stereo',valid&ind&(a['rho']>0),lk)]:
            for tracker,xy in preds.items():
                if name!='LiDAR' and tracker in ['KLT','stereo']:continue
                q=keep
                err=signed(xy-ref,u)[q]
                side=signed(xy-ref,u[:,::-1]*[1,-1])[q]
                if tracker=='latest':old=err
                delta=abs(err)-abs(old)
                stamp=t[j][ix][q]
                lo,hi=ci(delta,stamp)
                bl,bh=ci(err,stamp)
                rows.append(dict(key=key,group=group,ref=name,tracker=tracker,N=q.sum(),points=len(np.unique(a['meta']['point_id'][q])),bias=err.mean(),bias_lo=bl,bias_hi=bh,med=np.median(err),mae=abs(err).mean(),medae=np.median(abs(err)),p90=np.percentile(abs(err),90),mae_delta=delta.mean(),lo=lo,hi=hi,lateral=abs(side).mean(),neg=np.mean(err<0),wins=np.mean(delta<0)))
    return rows
if __name__=='__main__':
    rows=sum([compare(key)for key in ['pathA','pathB']],[])
    save('contrast',rows)
    for r in rows:
        if r['ref'] in ('LiDAR','KLT') and r['group'] in ('fb','ncc90'):
            print(*(r[k]for k in ['key','group','ref','tracker','N']),*[round(float(r[k]),3)for k in ['bias','med','mae','medae','mae_delta','lo','hi','wins']])
