import numpy as np,csv
from scipy.stats import spearmanr
def save(name,rows):
    with open(name+'.csv','w')as f:
        out=csv.DictWriter(f,rows[0]);out.writeheader();out.writerows(rows)
def read(key):
    a=dict(np.load('inputs/'+key+'.npz'))
    m=a['meta'];t=np.load('inputs/'+key+'-stamp.npy')
    age=(m['target']-m['source']).astype(int)
    s=np.where(t>=0,m['source'][:,None]+11-t,-1).astype(int)
    j=np.where(t>=0,s+age[:,None],-1)
    assert np.all((s[t>=0]%2==0)&(s[t>=0]>=0)&(j[t>=0]<=11))
    ord0=(11-s-age[:,None])//2
    if 'line' not in a:
        a.update(stamp=t,slot=s,pos=j,age=age,rank=ord0)
        return a
    e=np.sum(a['coords']*a['line'][:,None,:2],axis=2)+a['line'][:,None,2]
    full=(a['count']==(11-age)//2+1)
    np.testing.assert_array_equal(np.where(t>=0,ord0,-1)[full],np.where(t>=0,np.arange(6),-1)[full])
    a.update(stamp=t,slot=s,pos=j,age=age,rank=ord0,err=e,full=full)
    return a
def ci(diff,frame):
    block=np.unique(frame//2,return_inverse=True)[1].ravel()
    sums=np.bincount(block,weights=diff);counts=np.bincount(block)
    ix=np.random.default_rng(42).integers(len(counts),size=(5000,len(counts)))
    return np.percentile(sums[ix].sum(1)/counts[ix].sum(1),[2.5,97.5])
def corr(x,y):
    return np.corrcoef(x,y)[0,1]
def run():
    slots=[];summary=[];lags=[];pos=[]
    for key in ('ct3','hold'):
        a=read(key)
        for age in range(1,10):
            mask=(a['age']==age)&a['full']
            L=1+(11-age)//2
            e=a['err'][mask,:L]
            xy=a['coords'][mask,:L]
            t=a['meta']['target_s'][mask]
            for i in range(L):
                y=e[:,i]
                idx=a['slot'][mask,i]
                assert idx.min()==idx.max()
                slots.append(dict(key=key,age=age,rev=i+1,source=idx[0],target=idx[0]+age,N=len(e),signed=y.mean(),bias=np.median(y),mae=abs(y).mean(),median=np.median(abs(y)),p95=np.percentile(abs(y),95),tail=np.mean(abs(y)>3)))
            for lag in range(1,L):
                x=e[:,:-lag].ravel();y=e[:,lag:].ravel()
                lags.append(dict(key=key,age=age,lag=lag,N=len(x),pearson=corr(x,y),spearman=spearmanr(x,y).statistic,agree=np.mean(x*y>0)))
            d=e[:,-1]-e[:,0]
            m=abs(e[:,-1])-abs(e[:,0]);lo,hi=ci(m,t);l,r=ci(d,t)
            # Same source-target pair, center each set of residuals to remove frame-level shift.
            frame=np.unique(t,return_inverse=True)[1].ravel()
            y=e-np.vstack([np.bincount(frame,weights=v)[frame]/np.bincount(frame)[frame]for v in e.T]).T
            v=xy[:,-1]-xy[:,0]
            summary.append(dict(key=key,age=age,N=len(e),revisions=L,first=abs(e[:,0]).mean(),last=abs(e[:,-1]).mean(),mae_gap=m.mean(),gap_lo=lo,gap_hi=hi,signed=d.mean(),signed_lo=l,signed_hi=r,du=v[:,0].mean(),dv=v[:,1].mean(),dx_median=np.median(np.linalg.norm(v,axis=1)),rho=spearmanr(e[:,0],e[:,-1]).statistic,centered=spearmanr(y[:,0],y[:,-1]).statistic))
        mask=(a['age']<=3)&a['full']
        for k in range(5):
            for side in ['front','back']:
                if side=='front':col=a['count'][mask]-1-k
                else:col=np.full(mask.sum(),k)
                y=a['err'][np.flatnonzero(mask),col]
                pos.append(dict(key=key,side=side,offset=k,N=len(y),mae=np.mean(abs(y)),signed=y.mean(),tail=np.mean(abs(y)>3)))
    save('slots',slots);save('age',summary);save('correlation',lags);save('short',pos)
if __name__=='__main__':run()
