import experiment as e
import numpy as np, inspect, warnings
code=inspect.getsource(e.fit_bias).replace('X@z',"np.einsum('ij,j->i',X,z)").replace('X.T @ (w[:, None]*X)',"np.einsum('ij,ik,i->jk',X,X,w)").replace('X.T @ (w*yi)',"np.einsum('ij,i,i->j',X,w,yi)")
ns={'np':np}
exec(code,ns)
for name in e.routes[:6]:
    a=e.read(name)
    err=[]
    for end,n in a['edges'][24::10]:
        if n<10:continue
        b=a['pairs'][:n]
        with warnings.catch_warnings(record=True) as caught:
            v=e.fit_bias(b[:,0],b[:,1:])
        with np.errstate(all='raise'):
            ref=ns['fit_bias'](b[:,0],b[:,1:])
        np.testing.assert_allclose(v,ref,rtol=0,atol=1e-10)
        err.append(np.max(abs(v-ref)))
    print(name,len(err),max(err))
