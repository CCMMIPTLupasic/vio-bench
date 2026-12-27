"""Chronological, purged forecast. All features computed before accessing GT labels."""
from labels import d,groups,write,ci
import numpy as np
from scipy.spatial.distance import cdist
from scipy.optimize import minimize
from scipy.special import expit
from scipy.stats import rankdata

def auc(p,b):
 n=b.sum()
 return (rankdata(p)[b].sum()-n*(n+1)*.5)/(n*(len(b)-n))

def ap(p,b):
 # Threshold ties belong to a single precision-recall step.
 j=np.argsort(-p)
 ends=np.flatnonzero(np.r_[np.diff(p[j])!=0,True])
 tp=np.cumsum(b[j])[ends]
 return np.sum(np.diff(np.r_[0,tp])*tp/(ends+1))/b.sum()

def fit(x,y,train):
 mu=x[train].mean(0);sd=x[train].std(0).clip(1.e-6)
 X=np.c_[np.ones(len(x)),(x-mu)/sd][train];Y=y[train]
 def objective(b):
  z=np.einsum('ij,j->i',X,b)
  return (np.sum(np.logaddexp(0,z)-Y*z)+.5*b[1:]@b[1:],np.einsum('ij,i->j',X,expit(z)-Y)+np.r_[0,b[1:]])
 model=minimize(objective,np.zeros(X.shape[1]),method='L-BFGS-B',jac=True)
 if not model.success:raise RuntimeError(model.message)
 w=model.x[1:]/sd
 return np.r_[model.x[0]-mu@w,w]

def features(a,center):
 age=a[:,1]-a[:,0]
 q=a[:,7]
 flow=a[:,5:7]-a[:,3:5]
 radius=np.linalg.norm(a[:,3:5]-center,axis=1)
 norm=lambda x:np.linalg.norm(x,axis=1)
 revision=a[:,8:10]
 v=norm(revision)
 f=norm(flow)
 prior=np.log1p(100*(1-q))
 basic=np.c_[np.log1p(age),np.log1p(f),radius,radius**2,abs(a[:,3:5]-center),np.minimum(100.,f)/age,a[:,10]]
 own=np.c_[basic,prior,(1-q),np.log1p(v),np.log1p(v*10),a[:,11],np.log1p(norm(a[:,12:14]))]
 g=np.zeros((len(a),4));peers=np.zeros((len(a),9));fake=np.zeros_like(peers)
 rng=np.random.default_rng(16)
 for idx in groups(a):
  if len(idx)<2:continue
  dist=cdist(a[idx,3:5],a[idx,3:5])
  np.fill_diagonal(dist,np.inf)
  weight=np.exp(-.5*(dist/24.)**2)
  weight[dist>60]=0.
  sumw=weight.sum(1)
  weight/=np.maximum(.35,sumw[:,None])
  def avg(x):return np.einsum('ij,j...->i...',weight,x[idx])
  rev=avg(revision/np.sqrt(1+v**2)[:,None])
  r=a[:,12:14];rn=norm(r[idx])
  r0=r[idx]-np.median(r[idx],axis=0)
  rr=np.einsum('ij,jk->ik',weight,r0/np.sqrt(1+norm(r0)**2)[:,None])
  g[idx]=np.c_[prior[idx],v[idx],np.log1p(f[idx]),np.log1p(rn)].mean(0)
  peers[idx]=np.c_[np.log1p(sumw),avg(prior),avg(np.log1p(v)),norm(rev),avg(1-q),norm(rr),
        (rr*r0).sum(1)/np.sqrt(1+norm(r0)**2),avg(np.log1p(norm(r))),avg(a[:,11])]
  fake[idx]=peers[rng.permutation(idx)]
 return {'age_flow':basic,'individual':own,'pair':np.c_[own,g],'permuted':np.c_[own,g,fake],'neighbors':np.c_[own,g,peers]}

def evaluate(a,signed,models):
 train=a[:,1]<=500;test=a[:,1]>=600
 assert a[train,1].max()<a[test,0].min()
 results=[]
 for px in (2,5):
  pred={}
  y=abs(signed)>px
  for mode,x in models.items():
   w=fit(x,y,train)
   p=expit(w[0]+np.einsum('ij,j->i',x,w[1:]))
   pred[mode]=p
   for name,filt in [('all',test),('trusted',test&(a[:,7]>=.85)),('new',test&(a[:,1]-a[:,0]==1))]:
    b=y[filt];prob=p[filt]
    loss=(b-prob)**2
    z=pred.get('pair',p)[filt]
    delta=(b-z)**2-loss
    lo,hi=ci(a[filt,1]*.12,delta)
    row=dict(threshold=px,method=mode,split=name,n=len(b),bad=int(b.sum()),fraction=b.mean(),auc=auc(prob,b),ap=ap(prob,b),brier=loss.mean(),gain=delta.mean(),lo=lo,hi=hi)
    results.append(row)
    if name=='all':print(px,mode,len(b),np.round([row[k] for k in ('fraction','auc','ap','brier','gain','lo','hi')],6))
 return results

if __name__=='__main__':
 with np.load(d/'labelled.npz') as z:
  a=z['rows'].astype(float); signed=z['signed']
 models=features(a,[319.5,199.5])
 write('forecast.csv',evaluate(a,signed,models))
