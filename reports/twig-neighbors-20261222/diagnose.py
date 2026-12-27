from stencil import *
from features import features
from neighbors import dense
from scipy.stats import rankdata

def auc(bad,score):
    nb=bad.sum()
    return (rankdata(score)[bad].sum()-nb*(nb+1)/2)/(nb*(len(bad)-nb)) if 0<nb<len(bad) else np.nan

def grove(n):
    z=np.genfromtxt('inputs/grove.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    z=z[(z['scene']==n)&(z['accepted']==1)]
    a,b=[cv2.imread('inputs/'+n+str(i)+'.png',0)for i in [0,1]]
    rows=np.column_stack([z[k] for k in ('x','y','x','y','vx','vy')])
    s=sample(a,b,rows)
    return z['epe'],z['fb'],z['photo'],dense(s),np.zeros(len(s))

def m3ed(n):
    a=np.load('inputs/'+n+'-pixels.npz')['a']
    oo=np.load('inputs/'+n+'-obs.npz')
    r=np.split(oo['rows'],oo['cut'][:-1])
    h=features(n)
    v=np.vstack([f[r[k//2][:,1]==r[k//2][:,0]+1]for k,f in h.items()])
    assert len(v)==len(a)
    ok=(a[:,11]>0)&(a[:,12]>0)&(a[:,6]<.5)
    return abs(a[ok,9]),a[ok,6],a[ok,7],v[ok,1:5],a[ok,0]

def compare(n):
    err,fb,photo,x,frame=grove(n)if n.startswith('Grove')else m3ed(n)
    err=err.astype(float)
    names=['pair','four','agree']
    weights={k:x[:,i]for i,k in enumerate(names)}
    scores={'fb':fb,'photo':photo,**weights}
    bad=err>1.
    save_rows=[]
    for group in ('available','same','all'):
        for m,score in scores.items():
            score=score.copy()
            if group=='available':ok=np.isfinite(score)
            if group=='same':ok=np.isfinite(x[:,2])
            if group=='all':
                ok=np.ones(len(err),bool)
                score[~np.isfinite(score)]=-1.
            y=bad[ok];s=score[ok]
            indices=np.argsort(-s,kind='stable')[:round(.10*len(y))]
            hit=y[indices].sum()
            save_rows.append(dict(route=n,group=group,method=m,n=len(y),bad=int(y.sum()),auc=auc(y,s),hit=int(hit),rejected=len(indices),
                                  recall=hit/y.sum(),precision=hit/len(indices),fb_auc=auc(y,fb[ok]),photo_auc=auc(y,photo[ok])))
    # Within-pair ranking, select 10% of all in each source-target pair, no future information.
    rows=[]
    for i,j in zip(np.r_[0,np.flatnonzero(np.diff(frame))+1],np.r_[np.flatnonzero(np.diff(frame))+1,len(frame)]):
        limit=int(round(.1*(j-i)))
        if limit==0:continue
        y=bad[i:j]
        for m,s in scores.items():
            values=s[i:j].copy()
            values[~np.isfinite(values)]=-1.
            chosen=np.argsort(-values,kind='stable')[:limit]
            rows.append(dict(route=n,frame=int(frame[i]),method=m,n=len(y),bad=y.sum(),rejected=limit,hit=y[chosen].sum()))
    save(f'ct/{n}-frame',rows)
    np.savez_compressed('measurements/'+n+'-quality',error=err,frame=frame,**scores)
    for r in save_rows:
        if r['group']=='all':print(n,r['method'],r['bad'],r['n'],r['hit'],round(r['recall'],3),round(r['auc'],3))
    return save_rows
if __name__=='__main__':
    save('quality',sum([compare(n)for n in ('Grove2','Grove3','m3ed','ponds','sand')],[]))
