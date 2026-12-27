from summary import *
from adaptive import conditional,system,marginal,update
ALL=data()
ALL.update(data('controls.csv'))
class Audit(Adaptive):
    def __call__(self,nodes,pairs,means=None):
        out=super().__call__(nodes,pairs,means)
        if len(self.records)%23==1:
            t,m,_,lr,lv,*_=self.records[-1]
            A,b,J,y=system(nodes,pairs,means,m)
            ell=np.array([lr,lv])
            mu,D,S,r=conditional(A,b,J,y)
            u,V,F,_=marginal(S,r,ell)
            # Direct joint precision for all poses and both biases plus gravity.
            H=A+vw._mul(J.T/V,J)
            x=np.linalg.solve(H,b+vw._mv(J.T/V,y))
            post=vw._mul(J,np.linalg.solve(H,J.T))
            C=S+np.diag(V)
            np.testing.assert_allclose(out.ravel(),x[:-9],atol=1.e-7)
            np.testing.assert_allclose(y-vw._mv(J,x),V*u,atol=1.e-7)
            np.testing.assert_allclose(post,np.diag(V)-np.linalg.inv(C)*np.outer(V,V),atol=1.e-7)
            # The EM step may not increase the penalized marginal cost.
            prior=np.asarray(self.records[-1][7:9])
            q=.24
            e1=update(S,r,prior,q,np.ones(2))
            assert marginal(S,r,e1)[-1]+np.sum((e1-prior)**2)/(2*q)<=marginal(S,r,prior)[-1]+1.e-7
        return out
def main():
    for n in ROUTES:
        a=dict(np.load('data/'+n+'.npz'));ref=dict(np.load('data/'+n+'-eval.npz'))
        solves=Audit()
        y=replay(a,solves)
        p=publish(a,y)
        validate(p,np.load('paths/'+n+'-rv.npz')['p'])
        for k in (21,101,2*(len(y)//4)+1):
            partial=dict(a)
            for key in ('poses','gyro'):partial[key]=a[key][:k]
            for key in ('cov','log'):partial[key]=a[key][:k//2]
            end=a['stamps'].searchsorted(y[k-1,0],side='right')
            for key in ('stamps','acc'):partial[key]=a[key][:end]
            solver=Adaptive()
            z=replay(partial,solver)
            validate(z,y[:k]);np.testing.assert_allclose(solver.records,solves.records[:len(solver.records)],atol=1.e-10)
        for (route,m),vals in ALL.items():
            if route!=n:continue
            ar=np.load('paths/'+n+'-'+m+'.npz');p=ar['p']
            cnt,val=independent(ref,p)
            assert cnt==vals['paired'] and abs(val-vals['ape'])<1.e-7
            np.testing.assert_array_equal(p[:,0],ref['live'][:,0])
            rec=ar['records']
            if m!='strict':
                assert abs(rec[:,3:5]).max()<np.log(4)+1.e-8
                np.testing.assert_array_equal(rec[:,:3],np.array(solves.records)[:,:3])
                if m=='matched':
                    r=np.array(solves.records);r=r[r[:,2]==1]
                    np.testing.assert_allclose(np.exp(-rec[0,3:5]),np.average(np.exp(-r[:,3:5]),axis=0,weights=r[:,1]))
        print(n,len(y),len(solves.records),'checks passed',flush=True)
    print('paired poses per variant',sum(ALL[n,'strict']['paired'] for n in ROUTES))
if __name__=='__main__':main()
