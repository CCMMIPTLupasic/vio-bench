"""Linearized 1D example. Variational pose + bias and Student precisions.
Point updates for log scales and (optional) sparse angle discrepancy.
One scalar angle increment per step, in degrees. No GT enters the solver.
"""
from naive import N,M,K,L,dt,nu,sv,sg,prior_bias,tau,phi,lap,block,simulate
import numpy as np
import csv
D=np.eye(L)-np.diag(np.full(L-1,phi),-1)
A=np.einsum("ij,i,ik->jk",D,[tau**-2]+[1/(tau**2*(1-phi**2))]*(L-1),D)

def log_variance(ell,S,d,lower):
    # Minimize (d sum ell + S @ exp(-ell) + ell.T @ A @ ell)/2 by constrained Newton.
    for _ in range(20):
        u=S*np.exp(-ell)
        grad=A@ell+.5*(d-u)
        active=(ell<=lower+1e-10)&(grad>0)
        if np.max(abs(grad[~active]),initial=0.)<1e-8: break
        H=A+.5*np.diag(u)
        H[active,:]=0.;H[:,active]=0.;H[active,active]=1.
        step=np.linalg.solve(H,np.where(active,0,grad))
        def cost(e):return .5*(d*e.sum()+S@np.exp(-e)+e@A@e)
        alpha=1.
        for _ in range(24):
            new=np.maximum(lower,ell-alpha*step)
            if cost(new)<=cost(ell)+1e-10:break
            alpha*=.5
        ell=new
    return ell

def gaussian(Wv,Wg,z,u,c):
    h=1/(Wv.sum(1)+Wg);cross=dt*Wg
    rhs=np.sum(Wv*z,axis=1)+(u+c)*Wg
    Pb=1/(prior_bias**-2+dt**2*Wg.sum()-cross@(h*cross))
    b=Pb*(dt*(Wg@(u+c))-cross@(h*rhs))
    x=h*(rhs-cross*b)
    Px=h+Pb*(h*cross)**2
    Pe=h+Pb*(dt-h*cross)**2
    return x,b,Px,Pe,Pb

def solve(z,u,mode='joint',lower=np.log(.25),maxiter=500):
    sparse=mode in ('fixed','joint','map')
    adaptive=mode not in ('fixed','fixed_no_slack')
    trace=mode!='map'
    ev=np.zeros(L);eg=np.zeros(L);c=np.zeros(N);w=np.ones_like(z)
    old=np.zeros(2*L+N+N*M)
    for it in range(maxiter):
        V=sv**2*np.exp(ev[block]);G=sg**2*np.exp(eg[block])
        Wv=w/V[:,None];Wg=1/G
        # Exact Gaussian update with shared unknown bias using the Schur complement.
        x,b,Px,Pe,Pb=gaussian(Wv,Wg,z,u,c)
        # Student-t latent precision and independent Laplace discrepancy.
        rv=(x[:,None]-z)**2+float(trace)*Px[:,None]
        w=(nu+1)/(nu+rv/V[:,None])
        r=x+dt*b-u
        if sparse:c=np.sign(r)*np.maximum(0.,abs(r)-G/lap)
        rg=(r-c)**2+float(trace)*Pe
        if adaptive:
            if mode!="gyro_only":ev=log_variance(ev,np.bincount(block,weights=(w*rv).sum(1)/sv**2),K*M,lower)
            if mode!="visual_only":eg=log_variance(eg,np.bincount(block,weights=rg/sg**2),K,lower)
        new=np.r_[ev,eg,c,w.ravel()]
        change=max(abs(new-old))
        if change<1e-6:break
        old=new
    return dict(x=x,b=b,ev=ev,eg=eg,c=c,sd=np.sqrt(Px),iter=it+1,change=change)

def experiment(case,spike,variable):
    modes=['fixed_no_slack','fixed','map','no_slack','joint','visual_only','gyro_only']
    rows=[]
    for seed in range(50):
        truth,b,z,u=simulate(seed,spike,variable)
        for mode in modes:
            r=solve(z,u,mode)
            err=r['x']-truth
            sig_g=np.exp(.5*r['eg']);sig_v=np.exp(.5*r['ev'])
            rows.append(dict(seed=seed,mode=mode,rmse=np.sqrt(np.mean(err**2)),bias_error=abs(b-r['b']),
                      video_high=np.mean(sig_v[2:4]),gyro_high=np.mean(sig_g[6:8]),
                      gyro_normal=np.median(sig_g[[0,1,2,3,4,5,8,9]]),floor_share=np.mean(sig_g<.50001),
                      outlier_error=abs(err[49]),max_slack=max(abs(r['c'])),change=r['change'],iterations=r['iter']))
            if case=='toy' and not seed:np.savez(mode+'.npz',**r,truth=truth,z=z,u=u)
    with open(case+'.csv','w') as f:
        writer=csv.DictWriter(f,rows[0]);writer.writeheader();writer.writerows(rows)
    for mode in modes:
        a=[r for r in rows if r['mode']==mode]
        print(case,mode,{k:round(float(np.median([r[k] for r in a])),5) for k in a[0] if k not in ('seed','mode')},'max_change',max(r['change'] for r in a),flush=True)
if __name__=='__main__':
    experiment('toy',True,True)
    experiment('without_spike',False,True)
    experiment('constant',False,False)
