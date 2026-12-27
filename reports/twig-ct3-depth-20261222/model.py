"""One predicted coordinate per observed point and target. No pose labels at prediction."""
import numpy as np
from scipy.stats import t
from stats import read,save,ci
NU=4
def gls(K):
    w=np.linalg.solve(K,np.ones(len(K)))
    return w/w.sum(),1/w.sum()

def fit(a):
    model={};rows=[]
    for age in range(1,10):
        use=(a['age']==age)&a['full']
        L=1+(11-age)//2
        e=a['err'][use,:L]
        x=a['coords'][use,:L]
        shift=np.median(x-x[:,:1],axis=0)
        K=np.einsum('ij,ik->jk',e,e)/len(e)
        for k in range(200):
            radius=np.einsum('ij,jk,ik->i',e,np.linalg.inv(K),e)
            w=(NU+L)/(NU+radius)
            new=np.einsum('ij,i,ik->jk',e,w,e)/len(e)
            if np.allclose(new,K,rtol=1.e-9,atol=1.e-10):break
            K=new
        else:raise ValueError('Student fit failed')
        model[age]=(K,shift)
        q,var=gls(K)
        for j in range(L):
            rows.append(dict(age=age,version=j+1,weight=q[j],offset_x=shift[j,0],offset_y=shift[j,1],shape=K[j,j],gls_scale2=var))
    save('parameters',rows)
    return model

def predict(model,xy,count,age,rank):
    ii=np.arange(len(xy))
    latest=xy[ii,count-1]
    result=dict(latest=latest,first=xy[:,0],mean=np.nanmean(xy,axis=1),corrected=latest.copy(),gls=latest.copy())
    scale=np.ones(len(xy)); df=NU+2*(count-1)
    bits=np.where(np.arange(6)<count[:,None],2**np.maximum(0,rank),0).sum(axis=1)
    for code in np.unique(age*100+bits):
        h,b=divmod(code,100)
        if h not in model:continue
        mask=np.flatnonzero(age*100+bits==code)
        r=np.flatnonzero(b&(1<<np.arange(6)))
        K,offset=model[h];V=K[np.ix_(r,r)]
        assert np.all(rank[mask,:len(r)]==r)
        q,v=gls(V)
        z=xy[mask,:len(r)]
        result['corrected'][mask]-=offset[r[-1]]
        u=np.einsum('ijk,j->ik',z,q)
        d=z-u[:,None]
        energy=np.einsum('ijk,jl,ilk->i',d,np.linalg.inv(V),d)
        result['gls'][mask]=u
        scale[mask]=v*(NU+energy)/df[mask]
    return result,scale,df

def choices(a,model):
    pred,s,df=predict(model,a['coords'],a['count'],a['age'],a['rank'])
    spread=2/a['meta']['uncertainty_px']**2
    weight=(df-2)/df/s
    weight[a['count']==1]=spread[a['count']==1]
    for name,p in pred.items():yield name,p,spread
    yield 'gls_var',pred['gls'],weight
    yield 'first_var',pred['first'],weight

def main():
    model=fit(read('ct3'));rows=[];cal=[]
    for key in ['ct3','hold','inclusive']:
        a=read(key)
        pred,s,df=predict(model,a['coords'],a['count'],a['age'],a['rank'])
        for group,mask in [('all',a['count']>=1),('short',a['age']<=3),('long',a['age']>=8)]:
            for name,p in pred.items():
                e=(a['line'][:,:2]*p).sum(axis=1)+a['line'][:,2]
                if name=='latest':ref=abs(e)
                d=(abs(e)-ref)[mask];l,r=ci(d,a['meta']['target_s'][mask])
                u=abs(e[mask])
                rows.append(dict(key=key,group=group,method=name,N=len(d),mae=u.mean(),med=np.median(u),p95=np.percentile(u,95),delta=d.mean(),lo=l,hi=r))
        if key=='inclusive':continue
        for name,S,D in [('posterior',s,df),('spread',a['meta']['uncertainty_px']**2/2,np.full_like(df,NU))]:
            z=abs(e)/np.sqrt(S)
            for label,idx in [('all',np.arange(len(z)))]+list(enumerate(np.array_split(S.argsort(),5))):
                cal.append(dict(key=key,model=name,bin=label,N=len(idx),mae=abs(e[idx]).mean(),scale=np.sqrt(S[idx]).mean(),cov68=np.mean(z[idx]<=t.ppf(.84,D[idx])),cov95=np.mean(z[idx]<=t.ppf(.975,D[idx])),nll=np.mean(.5*np.log(S[idx])-t.logpdf(z[idx],D[idx]))))
    save('pixel',rows);save('coverage',cal)
if __name__=='__main__':main()
