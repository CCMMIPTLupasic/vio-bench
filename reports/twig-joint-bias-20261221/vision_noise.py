from vision_test import *
def compute(n):
    D,K,T,C,t,obs=setup(n)
    o=read_obs(n)
    sd=np.full(len(o['dt']),np.nan)
    for i in np.flatnonzero(np.isfinite(o['klt'])):
        _,std,_,_,_=pair_stats(i,D,K,T,C,t,obs,o['axis'][i],FB[n])
        sd[i]=std/o['dt'][i]
    np.save('result/'+n+'-sigma.npy',sd)
    print(n,np.nanmedian(np.rad2deg(sd)),flush=True)
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:list(pool.map(compute,ROUTES))
