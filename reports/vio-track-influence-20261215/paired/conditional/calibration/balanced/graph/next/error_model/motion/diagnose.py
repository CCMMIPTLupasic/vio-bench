from estimate import *

def study(n,v):
    tag=n+'-'+v
    data=np.load(tag+'-data.npz')
    duration=np.ptp(load(n,v)['native'][:,0])
    rows=[];loss=[];information=[]
    for source in data.files:
        z=data[source]
        information.append(dict(ds=n,variant=v,source=source,**stats(z)))
        for model,terms,walk in [('linear','k',0.),('walk','k',1.e-5),('speed','kc',1.e-5),('lag','kd',1.e-5),('full','kcd',1.e-5),('static','kcd',0.),('faster','kcd',1.e-4)]:
            pooled=[]
            for j in [2,3,4]:
                cut=duration*j/5
                train=z[z[:,1]<=cut]
                future=z[(z[:,0]>=cut)&(z[:,1]<=(j+1)*duration/5+1.e-6)]
                assert train[-1,1]<=future[0,0]
                p,s=estimate(train,terms,walk)
                err=np.degrees(future[:,5]-predict(future,p))
                pooled.extend(err)
                rows.append(dict(ds=n,variant=v,source=source,model=model,cut=cut,b=p[0],k=p[1],c=p[2],d=p[3],sc=s[1],n=len(future),mae=np.mean(abs(err)),rmse=np.mean(err**2)**.5))
            err=np.array(pooled)
            loss.append(dict(ds=n,variant=v,source=source,model=model,n=len(err),mae=np.mean(abs(err)),rmse=np.mean(err**2)**.5))
    return rows,loss,information

if __name__=='__main__':
    rows=[];loss=[];information=[]
    for n in routes:
        for v in ['main','wide']:
            r,l,i=study(n,v)
            rows.extend(r);loss.extend(l);information.extend(i)
    for n in routes:
        for method in ('graph','pnp'):
            print(n,method,*[round(r['mae'],5) for r in loss if r['ds']==n and r['variant']=='main' and r['source']==method])
    write('folds.csv',rows)
    write('forecast.csv',loss)
    write('support.csv',information)
