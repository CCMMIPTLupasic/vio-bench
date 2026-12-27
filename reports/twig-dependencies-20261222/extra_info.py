from clouds import *
from depth_model import data
def additional():
    out=[];rng=np.random.default_rng(42)
    for n in cars+['middle']:
        if n=='middle':
            r=[g for g in read('middle')if g['accepted']=='1']
            ids=np.array([v['scene']for v in r]);a=col(r,'dx');b=col(r,'dy')
            groups=[('dx_dy',a,b),('abs_dx_dy',abs(a),abs(b)),('fb_epe',col(r,'fb'),col(r,'epe')),('photo_epe',col(r,'photo'),col(r,'epe'))]
        else:
            d=data(n);ids=d['frame'];x=np.hypot(d['rx']-d['u'],d['ry']-d['v']);y=abs(d['fb']/d['center']/d['Z']-1)
            groups=[('klt_depth',x,y),('risk_klt',d['risk'],x),('spread_depth',d['spread5'],y),('risk_depth',d['risk'],y)]
        for label,x,y in groups:
            m=np.isfinite(x+y);u=x[m];v=y[m];s=ids[m]
            idx=np.argsort(s);u=u[idx];v=v[idx];s=s[idx]
            counts=np.unique(s,return_counts=True)[1]
            ux,vy=[np.searchsorted(np.quantile(z,[.25,.5,.75]),z)for z in (u,v)]
            # MI conditioned on a single image pair with within-pair ranks, fixed strata
            pairs=[]
            for j in np.split(np.arange(len(s)),np.cumsum(counts)[:-1]):
                if len(j)<24:continue
                a,b=[np.searchsorted(np.quantile(z[j],[.25,.5,.75]),z[j])for z in (u,v)]
                q=mi(a,b,4)-np.mean([mi(a,rng.permutation(b),4)for _ in range(12)])
                pairs.append([len(j),q,rho(u[j],v[j])])
            p=np.array(pairs)
            out.append(dict(route=n,kind=label,N=len(s),rho=rho(u,v),bits=mi(ux,vy,4),pairs=len(p),median_in_pair_bits=np.nanmedian(p[:,1])if len(p)else np.nan,median_in_pair_rho=np.nanmedian(p[:,2])if len(p)else np.nan))
    save('extra_info',out)
if __name__=='__main__':additional()
