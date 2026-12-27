from gain import *
from scipy.optimize import least_squares
def profile(n):
    real=load_obs(n);o,raw,c=data(n)
    q=estimate(o,c)
    mask=np.isfinite(o['z'])
    H=np.stack([np.ones(mask.sum()),o['omega'][mask],np.ones(mask.sum())],axis=1)
    assert np.linalg.matrix_rank(H)==2
    assert np.max(abs(np.einsum('ij,j->i',H,np.array([1.,0.,-1.]))))==0
    a=c['b_sd']**2;b=c['v_sd']**2
    info=np.sqrt(a*b/(a+b))
    other=dict(c,b_sd=c['v_sd'],v_sd=c['b_sd'])
    alternative=estimate(o,other)
    np.testing.assert_allclose(q[:,2]+q[:,4],alternative[:,2]+alternative[:,4],atol=1.e-10)
    np.testing.assert_allclose(q[:,3],alternative[:,3],atol=1.e-10)
    np.testing.assert_allclose(q[:,9],alternative[:,9],atol=1.e-10)
    i=np.flatnonzero(np.isfinite(q[:,0]))[-1]
    result=dict(route=n,steps=len(o['dt']),visual=mask.sum(),k_initial=100*c['k'],k_final=100*q[i,3],k_sd=100*q[i,7],
      b=q[i,2],v=q[i,4],sum=q[i,2]+q[i,4],sd=q[i,6],floor=info,swapped_b=alternative[i,2],swapped_v=alternative[i,4],
      delta_deg=np.nansum((alternative[:,0]-q[:,0])*o['dt']),gt_k=np.nan,gt_b=np.nan)
    if n in ROUTES[:4]:
        # Diagnostic regression of residual vs turn, never fed into the estimator.
        t=real['truth']-o['old']
        blocks=np.arange(0,len(t)-9,10)[:,None]+np.arange(10)
        keep=np.isfinite(t[blocks]).all(axis=1)
        w=o['omega'][blocks][keep].mean(1);y=t[blocks][keep].mean(1)
        s=max(np.median(abs(y-np.median(y)))/.67449,1.e-8)
        m=least_squares(lambda x:(x[0]+x[1]*w-y)/s,[0,c['k']],loss='soft_l1')
        result.update(gt_k=100*m.x[1],gt_b=m.x[0])
    print(n,np.round([result[x]for x in ['k_final','k_sd','gt_k','gt_b','b','v','swapped_b','swapped_v','delta_deg']],5))
    return result
if __name__=='__main__':save('identifiability.csv',list(map(profile,ROUTES)))
