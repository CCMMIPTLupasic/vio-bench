from replay import *
from scale_bias import marginal
from scipy.spatial.transform import Rotation
def numerical():
    rng=np.random.default_rng(108)
    R=Rotation.identity()
    for n in [3,6,12,16]:
        nodes=[];pairs=[]
        H=np.zeros((7*n+10,7*n+10));g=np.zeros(len(H))
        H[-10:-1,-10:-1]=vw._SHARED
        H[-1,-1]=.03**-2
        for i in range(n):
            idx=slice(7*i,7*i+7)
            v=rng.normal(size=3)*3
            f=rng.normal(size=3)
            c=rng.normal(size=(10,10))*np.array([.001]*9+[.003])[:,None]
            C=c@c.T
            node=with_prior(vw._node(.2*i,R,R,v,f,C,1.),C,1.)
            nodes.append(node)
            L=np.column_stack((vw._skew(v),-v,np.eye(3)))
            H[idx,idx]+=L.T@L/(.02**2+.002**2*np.dot(v,v))
            B=np.zeros((4,len(H)))
            B[:,7*i:7*i+4]=np.eye(4);B[3,-1]=-1
            H+=np.einsum('ki,kj->ij',B,np.linalg.solve(vw._prior(C,1.),B))
            if i:
                pair=vw._pair(nodes[-2],node)
                pairs.append(pair)
                ids=np.r_[7*(i-1):7*i+7,len(H)-10:len(H)-1]
                H[np.ix_(ids,ids)]+=pair[0];g[ids]+=pair[1]
        x0,d,I,h=marginal(nodes,pairs)
        np.testing.assert_allclose(x0,vw._solve(nodes,pairs),atol=2e-8,rtol=1e-8)
        exact=np.linalg.solve(H,g)
        pred=SlowBias(Config(.03,0)).solve(nodes,pairs)
        np.testing.assert_allclose(pred.ravel(),exact[:-10],atol=2e-8,rtol=1e-8)
        np.testing.assert_allclose(exact[-1],h/(I+.03**-2),atol=2e-8)
        print(n,'maxerr',abs(pred.ravel()-exact[:-10]).max())
    # Constant velocity makes scale indistinguishable from initial velocity.
    nodes=[with_prior(vw._node(i*.2,R,R,np.array([1.,0.,0.]),np.array([0.,0.,i*1.962]),None,1.),None,1.) for i in range(13)]
    pairs=[vw._pair(l,r) for l,r in zip(nodes,nodes[1:])]
    _,_,I,h=marginal(nodes,pairs)
    assert I<1e-6 and abs(h)<1e-6,(I,h)
    print('uniform motion',I,h)
if __name__=='__main__':numerical()
