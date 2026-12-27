from conditional_trial import *
def case_spread(b):
    rows=[]
    for seed in range(12):
        masks=[[],[]]
        for j,width in enumerate((.5,7.)):
            rows.extend([dict(bias=b,width=width,**r)for r in trial(seed,.7,.5,bias=b,width=width,masks=masks[j])])
        np.testing.assert_array_equal(masks[0],masks[1])
    for width in (.5,7.):
        v=[r for r in rows if r['support']=='moment' and r['width']==width]
        print(b,width,np.mean([r['spread']for r in v]),np.mean([r['b']for r in v]),np.std([r['b']for r in v]),flush=True)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:save('spread',sum(pool.map(case_spread,[-.5,0.,.5]),[]))
