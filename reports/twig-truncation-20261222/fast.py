from conditional_trial import *
def fast(b):
    rows=[dict(bias=b,**r)for seed in range(12)for r in trial(seed,.7,.5,bias=b,speed=2.)]
    for m in ['raw','gauss','moment','quantile']:
        v=[r for r in rows if r['support']==m]
        print(b,m,np.mean([r['spread']for r in v]),np.mean([r['b']for r in v]),np.std([r['b']for r in v]),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:save('fast',sum(pool.map(fast,[-.5,0.,.5]),[]))
