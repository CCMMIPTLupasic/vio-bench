"""Frozen out-of-route tests of spatial likelihood and geometric outlier ranking."""
import sys
import numpy as np
from labels import d,groups,write,ci,label,neighbors
from check_imu import study
from likelihood import pairs,margin,density,student
from predict import fit,auc,ap,features,expit
from rays import rotations,check_pair

def get(name):
 if name=='m3ed':
  z=np.load(d/'labelled.npz')
  r=np.load(d/'m3ed-rays.npz')['rays']
 else:
  label(name)
  neighbors(name)
  study(name)
  z=np.load(d/(name+'-labelled.npz'))
  inp=np.load(d/(name+'.npz'))
  obs=np.load(d/(name+'-fresh.npz'))
  a=obs['rows'].astype(float);K=inp['K']
  R,gaps=rotations(obs['clock'],K,inp['T'],inp['stamps'],inp['rates'])
  r=np.zeros((len(a),7))
  for j in groups(a):
   if len(j)<12:continue
   s,t=a[j[0],:2].astype(int)
   if gaps[s]==gaps[t]:r[j]=check_pair(a[j],K,R[t].T@R[s])
  np.savez_compressed(d/(name+'-rays.npz'),rays=r)
 return z['rows'].astype(float),z['signed'],z['normal'],z['time'],r[z['index']]

def model(a,r):
 individual=features(a,[319.5,199.5])['individual']
 gyro=np.c_[individual,np.log1p(abs(r[:,0])),np.minimum(5.,abs(r[:,0])),r[:,6]]
 return {'individual':individual,'rays':gyro,'context':np.c_[gyro,r[:,3:6]]}

def run(cases):
 a,e,n,t,r=get('m3ed')
 train=a[:,1]<=500
 _,b=margin(a,e,train)
 trainX=model(a,r)
 weights={(mode,px):fit(x,abs(e)>px,train) for mode,x in trainX.items() for px in (2,5)}
 results=[];lik=[]
 for name in ['m3ed']+cases:
  if name!='m3ed':a,e,n,t,r=get(name)
  test=(a[:,1]>=600) if name=='m3ed' else np.ones(len(a),bool)
  x=np.c_[np.ones(len(a)),np.log(a[:,1]-a[:,0]),np.log1p(100*(1-a[:,7])),np.log1p(np.linalg.norm(a[:,5:7]-a[:,3:5],axis=1))]
  scale=np.exp(np.einsum('ij,j->i',x,b))
  z,w,rad,dot,shuffled,clock,frame=pairs(a[test],e[test]/scale[test],n[test],t[test])
  likelihood=lambda dist:density(z,w,.78*dot*np.exp(-.5*(dist/40.)**2))
  for limit in [20,80]:
   j=rad<limit
   row=dict(ds=name,limit=limit,n=int(j.sum()),same_sign=np.mean((z*w*dot)[j]>0))
   for mode,ref in [('diagonal',density(z,w,0.)),('permuted',likelihood(shuffled)),('separate',student(z)+student(w))]:
    diff=(likelihood(rad)-ref)[j]
    lo,hi=ci(clock[j],diff)
    row.update({mode:diff.mean(),mode+'_lo':lo,mode+'_hi':hi})
   lik.append(row)
  pred=model(a,r)
  for px in (2,5):
   y=abs(e[test])>px
   for mode,x in pred.items():
    u=weights[mode,px]
    p=expit(u[0]+np.einsum('ij,j->i',x[test],u[1:]))
    loss=(p-y)**2
    if mode=='individual':base=loss
    lo,hi=ci(t[test],base-loss)
    results.append(dict(ds=name,method=mode,px=px,n=len(p),prevalence=y.mean(),auc=auc(p,y),ap=ap(p,y),brier=loss.mean(),gain=(base-loss).mean(),lo=lo,hi=hi))
  print(name,len(a),lik[-1]['diagonal'],results[-5]['auc'])
 write('transfer.csv',results);write('logscore.csv',lik)

if __name__=='__main__':run(sys.argv[1:])
