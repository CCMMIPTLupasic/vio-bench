import torch,numpy as np
from types import SimpleNamespace
from bias_joint import schur_column,columns
def test_bias_column_against_dense_solve():
    torch.manual_seed(711)
    n,m,e=4,18,120
    r,A,B,Z,M=[torch.randn(s,dtype=torch.double) for s in [(1,e,3,1),(1,e,3,6),(1,e,3,6),(1,e,3,1),(e,3,3)]]
    W=torch.rand_like(r)
    h=torch.rand(m,dtype=torch.double)
    res=torch.randn(m,dtype=torch.double)
    ii,jj=torch.randint(-3,n,(2,e));kk=torch.randint(0,m,(e,))
    active=torch.rand(e)>.2
    model=SimpleNamespace(M=M,depth_support=active)
    fb=64.
    v,u,l,b=columns(model,fb,r,A,B,Z,W,ii,jj,kk,n,h,res)
    J=torch.zeros(e*3+m,n*6+m+1,dtype=torch.double)
    for k in range(e):
        sel=slice(k*3,k*3+3)
        for ids,a in [(ii,A),(jj,B)]:
            if ids[k]>=0:J[sel,6*ids[k]:6*ids[k]+6]+=a[0,k]
        J[sel,n*6+kk[k]]=Z[0,k,:,0]
        if active[k]:J[sel,-1]=-M[k,:,2]/fb
    J[-m:,-m-1:-1]=torch.eye(m)
    J[-m:,-1]=-1./fb
    weights=torch.cat((W.flatten(),h))
    H=J.T@(weights[:,None]*J);g=J.T@(weights*torch.cat((r.flatten(),res)))
    H[-1,-1]+=1.
    C=n*6
    torch.testing.assert_close(torch.cat([v.flatten(),u,l[None]+1]),H[:,-1])
    torch.testing.assert_close(b,g[-1])
    E=H[:C,C:-1].reshape(1,n,6,m,1).transpose(2,3)
    q=1./torch.diag(H)[C:-1]
    ec=H[:C,C:-1]*q
    S=(H[:C,:C]-ec@H[C:-1,:C]).reshape(1,n,6,n,6).transpose(2,3)
    y=g[:C]-ec@g[C:-1]
    R,t,a,L,G=schur_column(S,y,E,q,g[C:-1],v,u,l+1.,b)
    dx=torch.linalg.solve(R.transpose(2,3).reshape(C,C),t)
    db=(G-a@dx)/L
    dz=q*(g[C:-1]-u*db-H[C:-1,:C]@dx)
    torch.testing.assert_close(torch.cat([dx,dz,db[None]]),torch.linalg.solve(H,g))
