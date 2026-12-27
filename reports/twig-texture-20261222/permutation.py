from grove import *
from scipy.spatial import cKDTree
def test(n,radius):
    z=np.load('inputs/'+n+'.npz');mask=z['F'][:,7]==1
    x=z['xy'][mask];err=z['F'][mask,5:7]-z['gt'][mask];bad=norm(err)>1
    u=err[bad]/norm(err[bad])[:,None]
    mix,d=patch(x,z['flow'])
    a,b=cKDTree(x).query_pairs(radius,output_type='ndarray').T
    i,j=cKDTree(x[bad]).query_pairs(radius,output_type='ndarray').T
    assert (bad[a]&bad[b]).sum()==len(i)
    rng=np.random.default_rng(42)
    def row(name,value,null):
        tails=min(1.,2*min(1+np.sum(null>=value-1e-10),1+np.sum(null<=value+1e-10))/(1+len(null)))
        return dict(route=n,radius=radius,measure=name,observed=value,mean=null.mean(),p025=np.percentile(null,2.5),p975=np.percentile(null,97.5),p_two=tails)
    out=[]
    for group,idx in [('random',np.zeros(len(x))),('mix',np.minimum(9,np.floor(mix*10)))]:
        keys=[np.flatnonzero(idx==k)for k in np.unique(idx)]
        v=[]
        for _ in range(50):
            shuffle=np.zeros((100,len(x)),bool)
            for k in keys:
                shuffle[:,k]=rng.permuted(np.broadcast_to(bad[k],(100,len(k))),axis=1)
            v.extend((shuffle[:,a]&shuffle[:,b]).sum(1))
        out.append(row(group,len(i),np.array(v)))
    def sim(u):
        return np.mean(np.sum(u[:,i]*u[:,j],axis=-1),axis=1)
    null=[]
    for _ in range(50):
        ix=rng.permuted(np.broadcast_to(np.arange(len(u)),(100,len(u))),axis=1)
        null.extend(sim(u[ix]))
    out.append(row('alignment',sim(u[None])[0],np.array(null)))
    return out
if __name__=='__main__':save('permutation',[r for n in ('Grove2','Grove3')for radius in [25,50]for r in test(n,radius)])
