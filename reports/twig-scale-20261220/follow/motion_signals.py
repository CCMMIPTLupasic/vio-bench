from setup_exp import *
from types import SimpleNamespace
def get(n):
    a=load(n); nodes=[]
    orig=vw._node
    def collect(*args):
        node=orig(*args);nodes.append(node)
        return node
    with patch.object(vw,'_node',collect):p,_=replay(a,None)
    e.validate(p,a['live'])
    arr=np.array([np.r_[x.time,x.velocity,x.force_mean,x.rotation.as_quat()] for x in nodes])
    np.save(out/(n+'.npy'),arr)
def signals(arr,span):
    t=arr[:,0];ix=np.searchsorted(t,t-span)
    for i,k in enumerate(ix):
        if i-k<4 or t[i]-t[k]<.8*span:continue
        ts=t[k:i+1]-t[k:i+1].mean()
        w=ts**2;w-=w.mean();w-=ts*(w@ts)/(ts@ts)
        z=w@arr[k:i+1,1:7]/(.5*abs(w).sum())
        yield i,z[:3],z[3:]
def probe(n):
    arr=np.load(out/(n+'.npy'));res=[]
    for span in (2.,3,6,9,12):
        ix,v,f=map(np.array,zip(*signals(arr,span)))
        d=f-v;m=(f+v)/2
        w=1/(.01+np.sum(d*d,1))
        z=(np.sum(m*d,1)*w).sum()/(np.sum(m*m,1)*w).sum()
        tr=np.load(here/'runs'/(n+'-smooth3.npz'))['trace']
        res.append(dict(route=n,span=span,raw=100*z,rms_v=np.sqrt(np.mean(np.sum(v*v,1))),rms_f=np.sqrt(np.mean(np.sum(f*f,1))),cos=(v*f).sum()/np.sqrt((v*v).sum()*(f*f).sum()),median_prior_share=100*np.median(400/(400+tr[:,6])),median_b=100*np.median(tr[:,4])))
    return res
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=3) as pool:list(pool.map(get,e.routes))
    rows=sum(map(probe,e.routes),[]);save(out/'signal.csv',rows)
    for n in e.routes:
        rs=[r for r in rows if r['route']==n]
        print(n,[round(r['raw'],1) for r in rs],[round(r['cos'],2) for r in rs],round(rs[0]['median_prior_share'],1),round(rs[0]['median_b'],2))
