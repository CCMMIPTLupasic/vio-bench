from compare import *
from stereo_observer import *
def estimate(n,D,obs,params):
    K=D['K'];fb=cams[n][0]
    out=np.full((len(obs),4,7),np.nan)
    for i,rows in enumerate(obs):
        for j,(v,r) in enumerate(pairs(rows,D['t'][2*i:2*i+3],D['stamps'],D['rates'],D['T'],K)):
            y=fit(v[:,2:4],v[:,4:6],v[:,6]*fb,K,r,**params)
            if y is not None:out[i,j]=y
    return out
def process(n):
    D,obs=read(n)
    out={}
    for key,params in [('all',{}),('pixel6',{'parallax':6}),('rotation',{'rot_sd':4})]:
        t0=time.time();out[key]=estimate(n,D,obs,params)
        u=out[key].reshape(-1,7)
        print(n,key,round(time.time()-t0,1),np.isfinite(u[:,0]).sum(),np.nanmedian(u,0).round(3),flush=True)
    np.savez_compressed(folder/(n+'-fit.npz'),t=D['t'][2::2],**out)
def evaluate_fit(n):
    f=np.load(folder/(n+'-fit.npz'));a=load(n);rows=[]
    for tag in ('all','pixel6','rotation'):
        for label,c in [('geo',Tune()),('direct',Tune(response='raw')),('paired',Tune(paired=True)),('noBand',Tune(band=0)),('floor20',Tune(band=.2)),('fixedBand',Tune(noise=0)),('strongInfo',Tune(rank=10.))]:
            key=tag+'-'+label
            z=history(f['t'],f[tag],c)
            p=replay(a,z);r=score(n,a,key,p)
            r.update(active_pct=100*np.mean(z[:,2]!=0.),avg_pct=100*np.mean(z[:,2]),neg_pct=100*np.mean(z[:,2]<0.))
            rows.append(r);np.savez_compressed('paths/'+n+'-'+key+'.npz',p=p,z=z)
            print(n,key,*[round(r[k],4) for k in ('ape','change','along10','across10','active_pct','avg_pct')],flush=True)
    save('fit-'+n+'.csv',rows)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        list(pool.map(process,sys.argv[1:]))
        list(pool.map(evaluate_fit,sys.argv[1:]))
