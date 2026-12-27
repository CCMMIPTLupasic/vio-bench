from local import *
from stats import save
def load(n):
    a=dict(np.load('inputs/'+n+'.npz'));b=dict(np.load('calc/'+n+'.npz'))
    o=a['obs'][b['ix']]
    ids,t=o[:,:2].astype(int).T
    p=a['points'][ids];s=p[:,0].astype(int)
    a.update(id=ids,s=s,t=t,src=p[:,1:3],rho=p[:,3],age=t-s,target=o[:,2:4],fb=o[:,4])
    a.update(b)
    return a
def past(a,score):
    # Max of previous observations, always excluding the current one.
    rows=np.zeros((len(a['points']),32))
    rows[a['id'],a['age']]=np.nan_to_num(score)
    return np.maximum.accumulate(rows,axis=1)[a['id'],a['age']-1]
def scores(a):
    s={}
    for model in ['aff','hom','depth']:
        z=a[model][:,4]
        s[model]=np.nan_to_num(z)
        s[model+'_max']=np.maximum(s[model],past(a,z))
    return s

def transverse(a):
    K=a['K'];T=a['T'];s=a['s'];t=a['t']
    rot=integrate(a['time'],a['stamps'],a['rates'])*Rotation.from_matrix(T[:3,:3])
    ray=np.c_[(a['src']-K[:2,2])/np.diag(K)[:2],np.ones(len(s))]
    x=(rot[t].inv()*rot[s]).apply(ray)
    base=x[:,:2]/np.maximum(.05,x[:,2:])*np.diag(K)[:2]+K[:2,2]
    h=a['depth'][:,:2]-base
    normal=h[:,::-1]*[1,-1]/np.maximum(norm(h)[:,None],1.e-10)
    return np.where((norm(h)>=1)&(x[:,2]>.05),abs(dot(a['target']-base,normal)),np.nan)
