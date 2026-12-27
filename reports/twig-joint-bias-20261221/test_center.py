from center import *
from correlations import truth
from scipy.stats import t as student,norm
def compute():
    rows=[];scores=[]
    data=read('vision')
    for n in ROUTES[:4]:
        o,gt=truth(n)
        e=np.rad2deg(o['klt']-gt)
        sigma=np.rad2deg(np.load('result/'+n+'-sigma.npy'))
        mask=np.isfinite(e+sigma)
        for tag,c in dict(raw=np.zeros_like(e),**offsets(n,o)).items():
            err=(e-np.rad2deg(c))[mask]
            rows.append(dict(route=n,model=tag,n=len(err),rmse=np.sqrt(np.mean(err**2)),bias=err.mean(),mae=np.mean(abs(err)),p95=np.quantile(abs(err),.95)))
        d=e[mask];s=sigma[mask]
        train=[v for v in data if v['route']!=n]
        et=np.array([float(v['klt'])for v in train]);st=np.array([float(v['std'])for v in train])
        for tag,v,x,w in [('standard',et/st,d/s,s),('constant',et,d,np.ones_like(d))]:
            pars=student.fit(v)
            loss=-student.logpdf(x,*pars)+np.log(w)
            pars0=student.fit(v,floc=0)
            loss0=-student.logpdf(x,*pars0)+np.log(w)
            scores.append(dict(route=n,model=tag,n=len(d),df=pars[0],center=pars[1],scale=pars[2],nll=loss.mean(),zero=loss0.mean(),coverage=np.mean(abs(x-pars[1])<=student.ppf(.95,pars[0])*pars[2])))
    save('center_angles.csv',rows)
    save('transfer.csv',scores)
if __name__=='__main__':compute()
