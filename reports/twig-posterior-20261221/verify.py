from posterior import *
from sensitivity import bank
from summary import read,matrix,col
from scipy.special import logsumexp
from scipy.integrate import quad
from scipy.stats import norm
def moments_check():
    for s,y,se in [(0.,.03,.02),(.02,.025,.01),(.01,-.02,.01),(-.01,-.04,.02)]:
        m,sd,p=moments(np.array(s),np.array(y),np.array(se))
        direction=np.sign(s) if s else 1
        val=lambda x: norm.pdf(x,scale=.05)*norm.pdf(y-s-direction*x,scale=se)*(2 if s else 1)
        a,b,c=[quad(lambda x:x**k*val(x),0 if s else -.6,.6,epsabs=1.e-12)[0] for k in range(3)]
        den=norm.pdf(y-s,scale=se)+a
        np.testing.assert_allclose([m,sd,p],[s+direction*b/den,np.sqrt(c/den-(b/den)**2),a/den],atol=1.e-9)
    print('Mixture moments verified by integration.',flush=True)

def dense(nodes,pairs,means,delta):
    path,z,k=joint_solution(nodes,pairs,means,delta)
    n=len(nodes);m=7*n+10
    A=np.zeros((m,m));b=np.zeros(m)
    A[-10:-1,-10:-1]=vw._SHARED
    A[-1,-1]=1.
    for j,u in enumerate(nodes):
        i=7*j;sl=slice(i,i+4)
        A[i:i+7,i:i+7]+=u.normal
        A[-1,sl]=A[sl,-1]=-delta[j]*u.scale_column
        A[-1,-1]+=delta[j]**2*u.scale_column[3]
        b[sl]+=means[j]*u.scale_column
        b[-1]-=means[j]*delta[j]*u.scale_column[3]
    for j,(H,v) in enumerate(pairs):
        ix=np.r_[7*j:7*j+14,m-10:m-1]
        A[np.ix_(ix,ix)]+=H;b[ix]+=v
    x=np.linalg.solve(A,b)
    np.testing.assert_allclose(path,x[:-10].reshape(-1,7),atol=1.e-8)
    np.testing.assert_allclose(z,x[-1],atol=1.e-8)

def check(n):
    a,g,t,z=load(n);ref=dict(np.load('data/'+n+'-eval.npz'))
    w=get_weights(t,z)
    q=grid(a,g,t)
    tr,logs=bank(a,g,t)
    # Product of predictive probabilities equals the integrated model evidence.
    np.testing.assert_allclose(logs[:,-1].sum(),logsumexp(logs[:,:-1].sum(0))-np.log(5),atol=1.e-7)
    np.testing.assert_allclose(tr[:,2],q[:,2],atol=1.e-10)
    fine=grid(a,g,t,step=.0005)
    delta=np.max(abs(fine[:,2]-q[:,2]))
    fp=run(a,t,np.clip(fine[:,2],-.2,.2),w)
    dv=abs(score(ref,fp)['ape']-float(matrix()[n,'dynamic_mean']['ape']))
    target=np.clip(q[:,2],-.20,.20)
    p=window(a,t,w,target)
    validate(publish(a,p),np.load('paths/'+n+'-dynamic_mean.npz')['p'])
    calls=[]
    def audit(nodes,pairs,means,sd):
        if len(calls)%55==0:dense(nodes,pairs,means,sd)
        calls.append(True)
        return joint_solution(nodes,pairs,means,sd)
    with patch('posterior.joint_solution',audit):
        u=window(a,t,w,target,q[:,3])
    validate(publish(a,u),np.load('paths/'+n+'-dynamic_full.npz')['p'])
    for k in [21,len(z)//2]:
        part=dict(a)
        for key in ('poses','gyro'):part[key]=a[key][:2*k+1]
        for key in ('cov','log','s'):part[key]=a[key][:k]
        end=a['stamps'].searchsorted(t[k],side='right')
        for key in ('stamps','acc'):part[key]=a[key][:end]
        cut=grid(part,g[:k],t[:k+1])
        np.testing.assert_allclose(cut,q[:k],atol=1.e-10)
        rates,_=bank(part,g[:k],t[:k+1])
        np.testing.assert_allclose(rates,tr[:k],atol=1.e-10)
        v=get_weights(t[:k+1],z[:k])
        spec=np.clip(cut[:,2],-.2,.2)
        validate(window(part,t[:k+1],v,spec),p[:2*k+1])
        validate(window(part,t[:k+1],v,spec,cut[:,3]),u[:2*k+1])
    print(n, 'prefix, dense and evidence OK. Half grid step |APE difference|',dv,'max change',delta,flush=True)
if __name__=='__main__':
    moments_check()
    for n in ROUTES:check(n)
    for file in ('seeds','sensitivity','rates','gates','results'):
        for r in read(file):
            assert r['paired']==matrix()[r['route'],'strict']['paired'] and np.isfinite(float(r['ape']))
    print('GT matches per variant:',int(col(matrix(),'strict','paired').sum()))
