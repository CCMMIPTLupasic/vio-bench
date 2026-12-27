"""Blocked test, model parameters estimated separately for each channel and route."""
from pathlib import Path
import numpy as np,csv,math
from scipy.special import gammaln,digamma
from scipy.optimize import minimize
from collections import defaultdict
def save(path,rows):
    with open(path,'w') as f:
        w=csv.DictWriter(f,rows[0]);w.writeheader();w.writerows(rows)
def read(path):
    with open(path) as f:return list(csv.DictReader(f))
def likelihood(kind,x,loc,s,nu):
    z=(x-loc)/s
    if kind=='N':return .5*np.log(2*np.pi)+np.log(s)+.5*z*z
    if kind=='L':return np.log(2*s)+abs(z)
    return np.log(s)+.5*np.log(np.pi*nu)+gammaln(nu/2)-gammaln((nu+1)/2)+.5*(nu+1)*np.log1p(z*z/nu)
def fit_student(x,fixed):
    m=np.median(x);sd=max(1e-10,np.median(abs(x-m)))
    # Bound running time for the dense reference. Deterministic independent sample.
    y=(x-m)/sd
    if len(y)>24000:y=np.random.default_rng(42).choice(y,24000,replace=False)
    def obj(p):
        loc,ls,ln=p;nu=4. if fixed else np.exp(ln);s=np.exp(ls);z=(y-loc)/s
        w=(nu+1)/(nu+z*z);k=np.log1p(z*z/nu)
        val=ls+.5*np.log(np.pi*nu)+gammaln(nu/2)-gammaln((nu+1)/2)+.5*(nu+1)*k.mean()
        g=[-np.mean(w*z)/s,1.-np.mean(w*z*z),0. if fixed else .5*(nu*(digamma(nu/2)-digamma((nu+1)/2)+k.mean())+1-np.mean(w*z*z))]
        return val,g
    r=minimize(obj,[0.,.2,np.log(4)],jac=True,method='L-BFGS-B',bounds=[(None,None),(-8,8),(np.log(.2),np.log(150.))])
    assert np.isfinite(r.fun) and (r.success or np.linalg.norm(r.jac)<1e-3),r
    return (m+sd*r.x[0],sd*np.exp(r.x[1]),4. if fixed else np.exp(r.x[2]))
def fit(x):
    med=np.median(x)
    return dict(N=(np.mean(x),np.std(x),0.),L=(med,np.mean(abs(x-med)),0.),T4=fit_student(x,True),T=fit_student(x,False))
def summarize(rows,keys):
    grouped=defaultdict(list)
    for r in rows:grouped[tuple(r[k] for k in keys)].append(r)
    result=[]
    for val,subset in grouped.items():
        scores={m:np.mean([r[m] for r in subset]) for m in ['N','L','T4','T']}
        result.append(dict(zip(keys,val),win=min(scores,key=scores.get),**scores,N_minus_L=scores['N']-scores['L'],L_minus_T=scores['L']-scores['T'],df=np.median([r['df'] for r in subset]),count=sum(r['count'] for r in subset),n=len(subset),tail=np.median([r['tail'] for r in subset])))
    return result
def analyze():
    allrows=[];results=[];parameters=[]
    for r in read('inventory.csv'):
        n,group,axis=r['route'],r['group'],r['axis']
        tx=np.load('samples/'+n+'-noise.npz')[group+'_'+axis];order=tx[:,0].argsort();t,x=tx[order].T
        u=np.unique(t);gap=6.
        if group.endswith('_quiet'):
            t=np.floor(t);u=np.unique(t);gap=0.
            if len(u)<4:continue
        if group.startswith('disp'):gap=2.
        if len(u)<4:continue
        folds=[];meta=dict(route=n,group=group,axis=axis)
        for k,subset in enumerate(np.array_split(u,4)):
            test=(t>=subset[0])&(t<=subset[-1]);train=(t<subset[0]-gap)|(t>subset[-1]+gap)
            if train.sum()<40 or test.sum()<10 or np.std(x[train])<1e-10:continue
            p=fit(x[train]);assert min(v[1] for v in p.values())>0
            scores={m:np.mean(likelihood(m,x[test],*v)) for m,v in p.items()}
            folds.append(dict(**meta,fold=k,ntrain=int(train.sum()),count=int(test.sum()),**scores,df=p['T'][2]))
        if len(folds)!=4:continue
        allrows.extend(folds)
        scores={m:np.average([z[m] for z in folds],weights=[z['count'] for z in folds]) for m in ['N','L','T4','T']}
        center=np.median(x);tail=np.percentile(abs(x-center),99)/max(1.e-12,np.median(abs(x-center)))
        results.append(dict(**meta,**scores,count=len(x),df=np.median([z['df'] for z in folds]),tail=tail,win=min(scores,key=scores.get)))
        for k,(loc,s,nu) in fit(x).items():parameters.append(dict(**meta,model=k,location=loc,scale=s,df=nu))
    routes=summarize(results,['group','route']);groups=summarize(routes,['group'])
    for name,rows in [('folds',allrows),('axes',results),('routes',routes),('groups',groups),('parameters',parameters)]:save(name+'.csv',rows)
    for r in groups:
        a=[x for x in routes if x['group']==r['group']]
        print(r['group'],r['count'],r['n'],''.join(x['win']+' ' for x in a),sum(x['N_minus_L']>0 for x in a),np.round([r[k] for k in ('N_minus_L','L_minus_T','df','tail')],3))
if __name__=='__main__':analyze()
