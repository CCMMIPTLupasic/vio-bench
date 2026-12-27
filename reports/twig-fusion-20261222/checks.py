"""Numerical, scope and no-look-ahead checks for the CPU experiment."""
from holdout import *
from unified import whiten
def numerical():
    rng=np.random.default_rng(42);n=100
    H=rng.standard_normal((n,2,10));r=rng.standard_normal((n,2));p=rng.standard_normal((n,2))*20
    p[:5]=0;std=rng.uniform(.7,3,n);s=rng.uniform(0,.1,n);s[5:10]=0
    h,e=whiten(H,r,std,s,p)
    for k in range(n):
        J=H[k];A=std[k]**2*np.eye(2)+s[k]**2*np.outer(p[k],p[k])
        np.testing.assert_allclose(h[k].T@h[k],J.T@np.linalg.solve(A,J),atol=1.e-10)
        np.testing.assert_allclose(h[k].T@e[k],J.T@np.linalg.solve(A,r[k]),atol=1.e-10)
    print('whitening ok')
def prefix_test():
    for n in ('m3ed','penno'):
        source=load(n)if n in GT else cached(n)
        a,init,st,w,acc,corr,meta=source
        assert np.isfinite(meta).all()
        before=run(n,'joint20',source,False)
        expected=read('runs/'+n+'-joint20')[0]
        np.testing.assert_allclose(before['ape'],float(expected['ape']),rtol=0.,atol=1.e-7)
        length=301
        count=(length-1)//2
        end=a['cut'][count-1]
        cut=dict(a,rows=a['rows'][:end],cut=a['cut'][:count],t=a['t'][:length])
        prefix=(cut,init[:length],st,w,acc,corr[:length],meta[:end])
        # Prevent writing output and directly compare all published poses.
        import fusion_run as f
        orig=f.score
        def compare(ref,path):
            truth=np.load('runs/'+n+'-joint20.npz')['path'][:length]
            np.testing.assert_allclose(path,truth,atol=1.e-10,rtol=0)
            return orig(ref,path)
        with patch.object(f,'score',compare):run(n,'joint20',prefix,False)
        print(n,'prefix ok')
if __name__=='__main__':numerical();prefix_test()
