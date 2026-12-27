import numpy as np,csv
from scipy.spatial.distance import pdist
from scipy.stats import rankdata
def save(name,rows):
    with open(name+'.csv','w') as stream:
        w=csv.DictWriter(stream,rows[0]);w.writeheader();w.writerows(rows)
def norm(x):return np.linalg.norm(x,axis=-1)
def auc(y,x):
    n=y.sum()
    if n==0 or n==len(y):return np.nan
    return (rankdata(x)[y].sum()-n*(n+1)*.5)/(n*(len(y)-n))
def patch(x,flow,r=8):
    u,v=x.T
    i,j=np.mgrid[-r:r+1,-r:r+1]
    d=flow[v[:,None]+i.ravel(),u[:,None]+j.ravel()]-flow[v,u][:,None]
    return (norm(d)>1.).mean(1),d.mean(1)
def study():
    records=[];spatial=[];sizes=[];by_scene=[]
    for n in ('Grove2','Grove3'):
        a=np.load('inputs/'+n+'.npz')
        F=a['F'];xy=a['xy'];gt=a['gt']
        accepted=F[:,7]==1
        e=F[:,5:7]-gt
        bad=norm(e)>1
        mix,d=patch(xy,a['flow'])
        both=(F[:,2]==1)&(F[:,12]==1)
        for mask,tag in [(accepted,'accepted'),(both&accepted,'common')]:
            for lo,hi in [(0,1.1),(0,.1),(.1,.3),(.3,1.1)]:
                use=mask&(mix>=lo)&(mix<hi)
                b=use&bad
                dot=(d[b]*e[b]).sum(1)
                cos=dot/np.maximum(norm(d[b])*norm(e[b]),1e-10)
                records.append(dict(route=n,group=tag,min=lo,max=hi,N=use.sum(),bad=b.sum(),risk=b.sum()/use.sum(),
                            cosine=np.mean(cos) if b.any() else np.nan,positive=np.mean(dot>0) if b.any() else np.nan,auc_mix=auc(bad[use],mix[use])))
        for j,w in enumerate((9,17,25)):
            for mask,tag in [(F[:,5*j+2]>0,'accepted'),(both&accepted,'common')]:
                err=norm(F[:,5*j:5*j+2]-gt)
                for subset,flag in [('all',np.ones(len(xy),bool)),('mixed',mix>=.3),('uniform',mix<.1)]:
                    k=mask&flag
                    sizes.append(dict(route=n,group=tag,window=w,subset=subset,N=k.sum(),bad=(err[k]>1).sum(),risk=(err[k]>1).mean(),mae=err[k].mean()))
        # With actual 2D reference, separate clustering of failures and alignment of their directions.
        pos=xy[accepted];b=bad[accepted];u=e[accepted]/np.maximum(norm(e[accepted])[:,None],1e-10)
        D=pdist(pos);i,j=np.triu_indices(len(pos),1)
        for lo,hi in [(0,25),(25,50),(50,100),(100,200),(0,1000)]:
            use=(D>=lo)&(D<hi);pair=b[i]&b[j]&use
            cos=np.sum(u[i[pair]]*u[j[pair]],1)
            spatial.append(dict(route=n,lo=lo,hi=hi,N=use.sum(),joint=pair.sum(),risk=2*pair.sum()/(b[i[use]].sum()+b[j[use]].sum()),cos=cos.mean(),same=(cos>0).mean()))
        by_scene.append(dict(route=n,success=accepted.sum(),bad=bad[accepted].sum(),auc_mix=auc(bad[accepted],mix[accepted]),auc_weak=auc(bad[accepted],-F[accepted,16]),auc_photo=auc(bad[accepted],F[accepted,9]),auc_fb=auc(bad[accepted],F[accepted,8]),auc_spread=auc(bad[accepted&both],norm(F[accepted&both,:2]-F[accepted&both,10:12]))))
    save('mixed',records);save('spatial',spatial);save('sizes',sizes);save('scene',by_scene)
if __name__=='__main__':study()
