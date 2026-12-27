from controls import *
from latent import derivative
def check(n):
    x=load(n) if n in GT else cached(n)
    a,init,st,w,acc,corr,meta=x
    # Compare against a previously computed solver with no new scale parameter.
    base,_=experiment(n,'px_fixed',x,False,fixed=0.)
    np.testing.assert_allclose(base,np.load(F/'runs'/f'{n}-base.npz')['path'],atol=1.e-8,rtol=0.)
    full=np.load('runs/'+n+'-'+PROPOSED+'.npz')
    # No GT or depth neighborhoods. Remove all subsequent input tracks.
    i=301;cut=a['cut'][:i//2];L=cut[-1]
    sub=dict(K=a['K'],T=a['T'],fb=a['fb'],cut=cut,rows=a['rows'][:L])
    path,h=experiment(n,PROPOSED,(sub,init[:i],st,w,acc,corr[:i],np.ones_like(meta[:L])),False)
    np.testing.assert_allclose(path,full['path'][:i],rtol=0,atol=1.e-8)
    np.testing.assert_allclose(h,full['history'][:len(h)],rtol=0,atol=1.e-8)
    tr=a['rows'][:cut[0]].astype(float);p=init[:3]
    assert len(tr)>0
    def fun(t):return joint_packet._vision(p,t,a['K'],a['T'],1.1)[0]
    D=derivative(p,tr,a['K'],a['T'],1.1,fun(tr))/(tr[:,6:7]*a['fb'])
    for coeff in [np.ones(len(tr)),(tr[:,2]-a['K'][0,2])/a['K'][0,0]]:
        def pert(d):
            t=tr.copy();t[:,6]-=d*coeff/a['fb']
            return fun(t)
        np.testing.assert_allclose((pert(1.e-4)-pert(-1.e-4))/2.e-4,D*coeff[:,None],atol=1.e-7,rtol=1.e-6)
    print(n,'OK',flush=True)
if __name__=='__main__':
    for n in ('m3ed','sand','penno','hall_night'):check(n)
