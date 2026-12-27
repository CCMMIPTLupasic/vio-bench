"""Cross-fitted temporal agreement of measured optical depth. Requires no truth trajectory."""
import numpy as np,zipfile,io,csv
from scipy.optimize import least_squares
def data(ds):
 with zipfile.ZipFile('depthTracks.zip') as z:
  a=np.load(io.BytesIO(z.read('rgbA/'+ds+'.npz')))
  seq,K,points=a['sequence'],a['K'],a['samples'].astype(float)
 groups=np.split(points,np.where(np.diff(points[:,0])!=0)[0]+1)
 assert len(groups)==len(seq)
 for info,q in zip(seq,groups):
  i,j=info[:2].astype(int)
  yield i,j,info[2:].reshape(3,3),K,q[:,1:3],q[:,3:5],q[:,5],q[:,6]

def temporal(ds):
 rows=[]
 for i,j,R,K,A,B,r,s in data(ds):
  valid=(s>0)&(r>0)
  if valid.sum()<20:continue
  X=(A[valid]-K[:2,2])/np.diag(K)[:2]
  Y=(B[valid]-K[:2,2])/np.diag(K)[:2]
  z=1/r[valid];h=1/s[valid]
  P=(np.c_[X,np.ones(len(X))]*z[:,None])@R.T
  Q=np.c_[Y,np.ones(len(Y))]*h[:,None]
  # Robustly fit residual small rotation + translation on alternating points.
  hold=np.arange(len(X))%2==0
  for train in (hold,~hold):
   c=P[train];v=Q[train];weight=np.ones(len(c))
   for _ in range(4):
    w=weight/weight.sum()
    a=w@c;b=w@v
    U,_,V=np.linalg.svd((c-a).T@(w[:,None]*(v-b)))
    U[:,-1]*=np.sign(np.linalg.det(U@V))
    F=U@V;offset=b-a@F
    residual=np.linalg.norm(c@F+offset-v,axis=1)
    weight=1/((.01+.005*z[train]**2)**2+residual**2)
   test=~train
   error=(P[test]@F+offset-Q[test])[:,2]
   rows.append(np.c_[z[test],h[test],error,np.full(len(error),i),np.full(len(error),j-i)])
 return np.vstack(rows)

def evaluate(name,a):
 z,h,r,i,lag=a.T
 take=lag==1
 print(name,len(r))
 for lo,hi in zip([.3,1,1.5,2,3,4,6],[1,1.5,2,3,4,6,10]):
  w=take&(z>=lo)&(z<hi)
  if w.sum()<100:continue
  print(lo,w.sum(),np.round(np.percentile(abs(r[w]),[50,68,95])*1.e3,1))

def fit(a):
 z,h,r,i,lag=a.T
 keep=(lag==1)&(z>.3)&(z<10)
 quantiles=np.arange(0.,1.01,.05)
 bins=np.quantile(z[keep],quantiles)
 x=[];y=[]
 for lo,hi in zip(bins,bins[1:]):
  w=keep&(z>=lo)&(z<hi)
  if w.sum()<25:continue
  x.append(np.median(z[w]))
  y.append(np.percentile(abs(r[w]),68.27)/np.sqrt(2.))
 x=np.asarray(x);y=np.asarray(y)
 return least_squares(lambda p:np.log(np.hypot(p[0],x*x*p[1])/y),[.005,.005],bounds=(.00001,.5),loss='soft_l1').x

def scores(name,table,params):
 z,h,r,i,lag=table.T
 results=[]
 for tag,scale in [('legacy',lambda z:.03+.02*z),('constant',lambda z:np.ones_like(z)*.03),('quadratic',lambda z:np.hypot(params[0],params[1]*z*z))]:
  # Use Z_i only for scoring to avoid widening intervals in retrospect.
  sigma=np.sqrt(2.)*scale(z)
  standardized=abs(r)/sigma
  for length in (1,4):
   use=lag==length
   nll=np.log(sigma)+2.5*np.log1p(standardized**2/4.)
   results.append(dict(ds=name,model=tag,lag=length,n=int(use.sum()),median_mm=np.median(abs(r[use]))*1e3,coverage_1=(standardized[use]<=1).mean(),coverage_2=(standardized[use]<=2).mean(),t4_mean_nll_const_omitted=nll[use].mean(),a=params[0],c=params[1]))
 return results
if __name__=='__main__':
 results=[]
 for name in ['grass2','grass1','rough']:
  a=temporal(name)
  np.savez_compressed(name+'-consistency.npz',table=a)
  if name=='grass2':params=fit(a);print('estimated',params)
  evaluate(name,a)
  results+=scores(name,a,params)
 with open('depth_uncertainty.csv','w') as f:
  w=csv.DictWriter(f,results[0].keys());w.writeheader();w.writerows(results)
