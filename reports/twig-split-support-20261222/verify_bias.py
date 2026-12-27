from validate_ct import *
import inspect
code=inspect.getsource(motion_bias.fit_bias).replace('X@z',"np.einsum('ij,j->i',X,z)").replace('X.T @ (w[:, None]*X)',"np.einsum('ij,ik,i->jk',X,X,w)").replace('X.T @ (w*yi)',"np.einsum('ij,i,i->j',X,w,yi)")
ns={'np':np};exec(code,ns)
tuning=streaming.StreamTuning(**run_online.stream_tuning('balanced-observer'))
for n in routes:
    a=load(n);diff=[]
    for end,m in a['edges'][tuning.bias_warmup-1::10]:
        if m>=10:
            b=a['pairs'][:m]
            x,y=b[:,0],b[:,1:]
            ref=motion_bias.fit_bias(x,y)
            with np.errstate(all='raise'):
                alt=ns['fit_bias'](x,y)
            np.testing.assert_allclose(ref,alt,rtol=0.,atol=1.e-12)
            diff.append(np.max(np.abs(ref-alt)))
    print(n,len(diff),max(diff))
