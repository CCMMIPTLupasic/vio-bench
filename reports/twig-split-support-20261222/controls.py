from run import *
from synthetic import trial
from tools.native_joint.latent import _fit
def simulation(bias):
    vals=[dict(truth=bias,**r)for seed in range(12)for r in trial(seed,.7,.5,fitfun=_fit,bias=bias)]
    for key in ['full','large','rank','random']:
        x=[v['b'] for v in vals if v['support']==key]
        print(bias,key,np.mean(x),np.std(x),flush=True)
    return vals
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        save('nonzero',sum(pool.map(simulation,[-.5,.5]),[]))
        list(pool.map(case,[(n,f'random{k}_soft',0)for k in range(1,5)for n in routes]))
