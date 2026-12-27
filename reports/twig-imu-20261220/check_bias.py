from stress import *
rows=[]
for n in routes:
    a=e.read(n)
    with warnings.catch_warnings():
        warnings.filterwarnings('ignore',category=RuntimeWarning,message='.*encountered in matmul',module='.*motion_bias')
        start=trace(a)
        for injected in [-.1,.1]:
            axis=-a['T'][:3,1]
            b=dict(a,rates=a['rates']+axis*np.deg2rad(injected))
            missed=residuals(a,b)
            change=trace(b)[:,1:]-start[:,1:]
            recovered=np.rad2deg(np.einsum('ij,j->i',change,axis))/injected
            rows.append(dict(route=n,constant_dps=injected,min_ratio=min(recovered),median_ratio=np.median(recovered),max_ratio=max(recovered),ambiguous_blocks=missed))
            assert np.all(abs(recovered-1)<.05)
write('bias-check.csv',rows)
