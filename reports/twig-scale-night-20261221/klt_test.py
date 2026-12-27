"""Re-run the CPU surrogate with raw KLT fits in the ten-second branch."""
from klt_only import *
from tools.native_joint import motion_bias
import inspect,warnings
def verify():
    code=inspect.getsource(motion_bias.fit_bias).replace('X@z',"np.einsum('ij,j->i',X,z)").replace('X.T @ (w[:, None]*X)',"np.einsum('ij,ik,i->jk',X,X,w)").replace('X.T @ (w*yi)',"np.einsum('ij,i,i->j',X,w,yi)")
    ns={'np':np};exec(code,ns)
    orig=motion_bias.fit_bias
    stats=[]
    def checked(*args,**kw):
        with warnings.catch_warnings(record=True) as caught:out=orig(*args,**kw)
        with np.errstate(all='raise'):alt=ns['fit_bias'](*args,**kw)
        np.testing.assert_allclose(out,alt,atol=1.e-10,rtol=0.)
        stats.append([np.max(abs(out-alt)),len(caught)])
        return out
    motion_bias.fit_bias=checked
    src=inspect.getsource(trial_klt).replace('if fn.is_file():return','if fn.is_file() and scenario!="clean":return').replace('s.stereo_guard.update=lambda','if s is streams[1]:continue\n        s.stereo_guard.update=lambda').replace('np.savez_compressed(dest/', '''if scenario=="clean":
        prev=np.load(dest/f'{n}-clean.npz')
        for k,v in poses.items():e.validate(v,prev[k])
    np.savez_compressed(dest/''').replace('save(str(fn),result)', '''save(str(fn),result)
    u=np.array(stats) if stats else np.zeros((1,2))
    save(str(dest/f"{n}-{scenario}.stats"),[dict(route=n,scenario=scenario,calls=len(stats),error=u[:,0].max(),warnings=int(u[:,1].sum()))])
    stats.clear()''')
    env=globals().copy();env['stats']=stats
    exec(src,env)
    for typ in sys.argv[1:] or scenarios:
        for n in records:
            if (dest/'stop').exists():return
            env['trial_klt'](n,typ)
if __name__=='__main__':verify()
