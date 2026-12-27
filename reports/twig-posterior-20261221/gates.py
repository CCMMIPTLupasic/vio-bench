from posterior import *
from scipy.special import ndtr
def motion_model(kind):
    def gate(ignored,s,m,threshold,require):
        if s==0.:return 0.
        oriented=np.sign(s)*m
        if kind=='sign':return s*float(oriented>0)
        if kind=='ignore':return s
        if kind=='cdf':return s*ndtr(oriented)
        if kind=='evidence':return s*max(0.,2*ndtr(oriented)-1.)
        raise ValueError(kind)
    return gate
def alternative(a,t,w,target,kind):
    base=MotionScale.update
    def confidence(self,nodes):
        r=base(self,nodes)
        if kind in ('sign','ignore'):return r
        return r*np.sqrt(400.+self.info)
    with patch.object(MotionScale,'update',confidence):
        return publish(a,window(a,t,w,target,gate=motion_model(kind)))
def test(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    w=get_weights(t,z)
    q=grid(a,g,t);target=np.clip(q[:,2],-.2,.2)
    result=[]
    for mode in ('sign','ignore','cdf','evidence'):
        result.append(metrics(n,mode,ref,alternative(a,t,w,target,mode)))
    for mode,adj in [('no_weights',np.ones_like(w)),('visual',np.column_stack([w[:,:2],np.ones_like(w[:,2:])])),('imu',np.column_stack([np.ones_like(w[:,:2]),w[:,2:]]))]:
        result.append(metrics(n,mode,ref,run(a,t,target,adj)))
    print(n, np.round([r['pct'] for r in result],2),flush=True)
    return result
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        save('gates.csv',sum(pool.map(test,ROUTES),[]))
