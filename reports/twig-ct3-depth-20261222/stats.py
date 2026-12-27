import numpy as np,csv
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
