from measure import *
from mixture import mixture
from scipy.stats import t as student
import json
def fit():
    c=gain();params=[];X=[];noise=[]
    obs={}
    for n in CAL:
        a=dict(np.load('signals/'+n+'.npz'))
        m=a['good']&(a['speed']>=.5)
        dt=a['dt'][m];y=np.rad2deg(a['diff'][m])/dt
        H=np.column_stack([np.ones(len(y)),np.rad2deg(a['turn'][m])/dt])
        beta=np.linalg.lstsq(H,y,rcond=None)[0]
        params.append(beta);X.append(H);noise.extend(y-np.einsum("ij,j->i",H,beta))
        a['error']=np.load('signals/'+n+'-judge.npy')
        for k in ('diff','turn','base','epi','error','dt'):obs.setdefault(k,[]).extend(a[k][m])
    X=np.vstack(X)
    s=np.dot(noise,noise)/(len(X)-2*len(CAL))
    S=np.cov(np.array(params).T)
    conf=dict(prior=dict(narrow=S.tolist(),wide=(S+s*np.linalg.inv(X.T@X/len(X))).tolist(),mean=np.mean(params,0).tolist(),variance=s))
    o={k:np.array(v) for k,v in obs.items()}
    for tag in ['base','epi']:
        y=o['error']+c*o['turn'];z=o[tag]-c*o['turn']
        m=np.isfinite(y+z)
        df,_,sd=student.fit(np.rad2deg(o[tag][m])/o['dt'][m],floc=0.)
        conf[tag]=dict(c=c,reference=dict(df=df,sd=sd),mixture=mixture(np.rad2deg(np.column_stack([y[m],z[m]]))),count=int(m.sum()))
    d=o['diff']+c*o['turn']
    z=o['base']-c*o['turn']
    m=np.isfinite(y+d)
    valid=m & np.isfinite(z)
    conf['both']=mixture(np.rad2deg(np.column_stack([y[valid],d[valid],z[valid]])))
    conf['blind']=mixture(np.rad2deg(np.column_stack([y[m],d[m]])))
    return conf
if __name__=='__main__':json.dump(fit(),open('model.json','w'),indent=2)
