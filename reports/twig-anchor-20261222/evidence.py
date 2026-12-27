from base import *
def matched(a,left,right):
    # Nearest reference disparity within one frame. 1/8 pixel maximum mismatch.
    f,d,r=a[:,:3].T
    l=np.flatnonzero(left);c=np.flatnonzero(right)
    if not len(l) or not len(c):return np.array([],int),np.array([],int)
    key=f.astype(float)*128.+r
    c=c[np.argsort(key[c])]
    j=np.searchsorted(key[c],key[l])
    x=c[np.maximum(j-1,0)];y=c[np.minimum(j,len(c)-1)]
    v=np.where(abs(key[x]-key[l])<=abs(key[y]-key[l]),x,y)
    ok=(f[v]==f[l])&(abs(r[v]-r[l])<=.125)
    return l[ok],v[ok]
def bootstrap(f,z):
    idx=(f//16).astype(int);u=np.unique(idx)
    if len(u)<5:return [np.nan]*2
    group=[z[idx==i] for i in u]
    rng=np.random.default_rng(42)
    return np.percentile([np.median(np.concatenate([group[i]for i in ids])) for ids in rng.integers(len(u),size=(1000,len(u)))],[2.5,97.5])
def run():
    data=[];contrasts=[];ranges=[]
    for n in cars:
        a=np.load('sparse/'+n+'.npz')['data'].astype(float);f,d,r,k,s,t,h,w,m,u,v=a.T
        assert np.all((d>.5)&(m>0)&(r>0))
        c=d+1.5;e=100*np.log(c/r);avg=100*np.log(m/r);stable=(k>=5)&(s<1.10)
        for tag,l in [('all',np.ones(len(a),bool)),('stable',stable),('close',stable&(abs(t)<.01))]:
            for stage,test in [('valid',l),('range',l&(d>2)),('filtered',l&(h>0)),('klt',l&(w>0))]:
                if not test.sum():continue
                lo,hi=bootstrap(f[test],e[test]) if stage=='klt' else [np.nan]*2
                data.append(dict(route=n,subset=tag,stage=stage,N=test.sum(),frames=len(np.unique(f[test])),px=np.median(c[test]-r[test]),center=np.median(e[test]),lo=lo,hi=hi,avg=np.median(avg[test]),signal=np.median((e-avg)[test]),abs_center=np.median(abs(e[test])),abs_avg=np.median(abs(avg[test])),frac=np.mean(abs(e[test])>abs(avg[test])),rho=rho((e-avg)[test],e[test])if test.sum()>3 else np.nan))
            for stage,mask in [('valid',l),('range',l&(d>2)),('filtered',l&(h>0))]:
                i,j=matched(a,l&(w>0),mask&(w==0))
                if not len(i):continue
                y=e[i]-e[j];lo,hi=bootstrap(f[i],y)
                contrasts.append(dict(route=n,subset=tag,ref=stage,n=len(i),unique=len(np.unique(j)),bias=np.median(y),lo=lo,hi=hi,center=np.median(e[i]),control=np.median(e[j]),px_gap=np.median(abs(r[i]-r[j]))))
        for lo,hi in zip([1.5,2.5,3.,3.5,4.,4.5,5.,6.,8.],[2.5,3.,3.5,4.,4.5,5.,6.,8.,65.]):
            for tag,l in [('all',np.ones(len(a),bool)),('stable',stable)]:
                mask=l&(r>=lo)&(r<hi)
                for stage,use in [('valid',mask),('range',mask&(d>2)),('filtered',mask&(h>0)),('klt',mask&(w>0))]:
                    if not use.any():continue
                    ranges.append(dict(route=n,subset=tag,stage=stage,low=lo,high=hi,N=use.sum(),bias=np.median(e[use]),avg=np.median(avg[use]),px=np.median((c-r)[use])))
    save('lidar',data);save('matched',contrasts);save('range',ranges)
if __name__=='__main__':run()
