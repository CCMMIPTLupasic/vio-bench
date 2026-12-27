from synthetic import trial,save,np
from tools.native_joint.latent import _fit
if __name__=='__main__':
    rows=[]
    for f,d in [(.7,.5),(.7,0),(0,.5),(0,0)]:
        results=[r for seed in range(12) for r in trial(seed,f,d,fitfun=_fit)]
        rows+=results
        for key in ('full','large','random','true','forecast','rank'):
            a=[r for r in results if r['support']==key]
            print(f,d,key,*[round(np.mean([r[x]for r in a]),4)for x in ('b','spread','sigma_b')],flush=True)
    save('synthetic_latent',rows)
