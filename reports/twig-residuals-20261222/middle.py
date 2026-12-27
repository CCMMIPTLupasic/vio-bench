from inputs import *
from zipfile import ZipFile
from scipy.special import gammaln,logsumexp
from scipy.optimize import minimize
def extract():
    blocks=[]
    with ZipFile('external/other-gt-flow.zip')as F,ZipFile('external/other-gray-twoframes.zip')as I:
        for name in sorted(F.namelist()):
            if not name.endswith('.flo'):continue
            n=name.split('/')[1];raw=F.read(name);assert raw[:4]==b'PIEH'
            w,h=np.frombuffer(raw,'<i4',2,4)
            flow=np.frombuffer(raw,'<f4',offset=12).reshape(h,w,2)
            a,b=[cv2.imdecode(np.frombuffer(I.read('other-data-gray/'+n+'/frame'+str(i)+'.png'),np.uint8),0)for i in (10,11)]
            assert a.shape==b.shape==(h,w)
            u=cv2.goodFeaturesToTrack(a,700,.005,10,blockSize=5)[:,0]
            u=u[((u>14)&(u<[w-14,h-14])).all(1)]
            v,fb,photo,pair=track(a,b,u)
            x,y=u.astype(int).T
            gt=u+flow[y,x]
            keep=(norm(gt-u)<1.e7)&(gt>=0).all(1)&(gt<[w,h]).all(1)
            usable=keep&pair&(v>=13).all(1)&(v<[w-13,h-13]).all(1)
            accepted=usable&(fb<.5)
            for i in np.flatnonzero(keep):
                blocks.append([n,*u[i],*v[i],*gt[i],*list(v[i]-gt[i]),norm(v[i]-gt[i]),fb[i],photo[i],int(usable[i]),int(accepted[i])])
            for i,image in enumerate([a,b]):cv2.imwrite('panels/'+n+str(i)+'.png',image)
    save('middle.csv',[dict(zip('scene x y vx vy gx gy dx dy epe fb photo usable accepted'.split(),b))for b in blocks])
def fit(x):
    # Signed 2D vector. Zero-centered spherical distributions; report mean joint negative log density.
    r2=(x*x).sum(1)
    gauss=lambda z,s:-np.log(2*np.pi*s*s)-z/(2*s*s)
    lap=lambda z,s:-np.log(2*np.pi*s*s)-np.sqrt(z)/s
    def student(z,a,b):
        s,v=np.exp([a,b]);return -np.log(2*np.pi*s*s)-.5*(v+2)*np.log1p(z/(v*s*s))
    t=minimize(lambda p:-student(r2,*p).mean(),np.log([.2,2]),bounds=[(-7,4),(-3,6)])
    assert t.success
    sg=(r2.mean()*.5)**.5;sl=np.sqrt(r2).mean()*.5
    def gm(z,s,p):return logsumexp(np.log(p)+gauss(z[:,None],s),axis=1)
    s=np.array([.18,1.]);p=np.array([.8,.2])
    for j in range(160):
        w=np.exp(np.log(p)+gauss(r2[:,None],s)-gm(r2,s,p)[:,None])
        p=w.mean(0);s=np.sqrt((r2[:,None]*w).sum(0)/(2*w.sum(0)))
    return dict(normal=lambda z:gauss(z,sg),laplace=lambda z:lap(z,sl),student=lambda z:student(z,*t.x),mix=lambda z:gm(z,s,p)),dict(gauss_sd=sg,lap_b=sl,t_sd=np.exp(t.x[0]),t_df=np.exp(t.x[1]),mix1=s[0],mix2=s[1],mix1_mass=p[0])
def analyze():
    d=np.genfromtxt('middle.csv',delimiter=',',names=True,dtype=None,encoding='utf8')
    good=d[d['accepted']==1];names=np.unique(good['scene'])
    x=np.column_stack([good['dx'],good['dy']])
    summary=[];cv=[]
    for n in list(names)+['all']:
        all=d[d['scene']==n] if n!='all'else d
        valid=all[all['usable']==1];m=valid[valid['accepted']==1]
        q=m['epe']
        summary.append(dict(scene=n,labeled=len(all),paired=len(valid),accepted=len(m),median=np.median(q),p90=np.percentile(q,90),p95=np.percentile(q,95),p99=np.percentile(q,99),mae=q.mean(),over1=(q>1).sum(),over3=(q>3).sum(),worst=q.max(),raw3=(valid['epe']>3).sum()))
        sel=good['scene']==n
        fun,params=fit(x[~sel])
        test=x[sel] if n!='all'else x
        cv.append(dict(scene=n,**{k:-fn((test*test).sum(1)).mean()for k,fn in fun.items()},**params))
    save('middle_summary.csv',summary);save('laws.csv',cv)
    for k in fun:print(k,np.mean([row[k]for row in cv[:-1]]))
    print(summary[-1],cv[-1])
    out=[]
    for key in ('photo','fb'):
        chunks=[np.array_split(np.argsort(good[key][good['scene']==n]),5)for n in names]
        for j in range(5):
            pieces=[good[good['scene']==n][parts[j]]for n,parts in zip(names,chunks)]
            e=np.concatenate(pieces)['epe'];out.append(dict(key=key,quintile=j+1,N=len(e),median=np.median(e),p95=np.percentile(e,95),over1=(e>1).mean(),over3=(e>3).mean()))
    save('risk.csv',out)
if __name__=='__main__':extract();analyze()
