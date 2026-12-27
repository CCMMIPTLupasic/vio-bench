"""Only the six scalar pair residuals change. Same calibration, strict scale check and KLT."""
from check_innovation import *
import inspect
env=dict(vars(vw))
src=inspect.getsource(vw._solve)
assert src.count('return (X[:, 9]')==1
exec(src.replace('return (X[:, 9]','return bias,(X[:, 9]'),env)
src=inspect.getsource(vw._pair)
exec(src[:src.index('    W = J.T.copy()')]+'''
    assert left.scale is None and right.scale is None
    scale=np.array([.0015]*3+[.12*np.sqrt(dt)]*3)
    return J/scale[:,None],target/scale
''',env)
core=env['_solve']
def trial(n):
    a=load(n);d=dict(np.load(cache/f'{n}.npz'))
    b=estimate(d['z'],d['h'],'base')
    out=[]
    for mode in ('L20','quad2','quad5'):
        checks=[];latest=[]
        def solve(nodes,pairs,means=None):
            J=np.stack([x[0] for x in pairs]);target=np.stack([x[1] for x in pairs])
            w=np.ones_like(target);D=np.stack([u.normal for u in nodes])
            rhs=np.stack([u.scale_column*m for u,m in zip(nodes,means)])
            prev=np.inf;costs=[]
            if mode.startswith('quad'):w*=float(mode[-1])
            for it in range(21 if mode=='L20' else 2):
                A=J.transpose(0,2,1)*w[:,None]
                normal=np.einsum('ijk,ikl->ijl',A,J);rhs0=np.einsum('ijk,ik->ij',A,target)
                assert np.isfinite(normal).all() and np.isfinite(rhs0).all()
                common,X=core(nodes,list(zip(normal,rhs0)),means)
                xx=np.c_[X[:-1],X[1:],np.broadcast_to(common,(len(J),9))]
                r=np.einsum('ijk,ik->ij',J,xx)-target
                assert np.isfinite(r).all()
                if it==0:latest.append(r[-1])
                square=r*r
                if mode.startswith('L'):
                    use=np.ones_like(w,dtype=bool)
                    if mode=='Lrot':use[:,3:]=False
                    if mode=='Lvel':use[:,:3]=False
                    # Smoothed independent Laplace of nominal variance 1. Smoothing = 0.1 sigma.
                    w=np.where(use,np.sqrt(2.)/np.sqrt(square+.01),1.)
                    loss=np.where(use,np.sqrt(2.)*np.sqrt(square+.01),.5*square)
                elif mode.startswith('quad'):
                    w=np.full_like(w,float(mode[-1]));loss=.5*square*w
                elif mode=='Tboth':
                    # Independent Student(4), scaled to nominal variance 1.
                    w=5/(2+square);loss=2.5*np.log1p(square/2)
                elif mode=='smooth':
                    w=1/np.sqrt(1+square);loss=np.sqrt(1+square)-1
                else:loss=.5*square
                cost=loss.sum()+.5*np.einsum('ij,ijk,ik->',X,D,X)-np.sum(rhs*X[:,:4])+.5*common@vw._SHARED@common
                assert cost<=prev+1.e-6*(1+abs(prev)),(n,mode,it,cost,prev)
                costs.append(cost);prev=cost
            if len(costs)>1:checks.append((costs[-2]-costs[-1])/max(1.,costs[0]-costs[-1]))
            return X
        with patch.object(vw,'_pair',env['_pair']),patch.object(vw,'_solve',solve):
            p=replay_cached(a,d,b,d['s'])
        if mode=='base':
            e.validate(p,np.load(OLD/f'paths/{n}-strict.npz')['p'])
            np.save('samples/'+n+'-post.npy',np.array(latest))
        r=e.score(a,p);m,u=independent(a,p)
        assert r['paired']==m and abs(r['ape']-u)<1.e-6
        out.append(dict(route=n,model=mode,last_step_fraction_p95=np.percentile(checks,95) if checks else 0.,**r))
        print(n,mode,round(r['ape'],6),flush=True)
    save('samples/'+n+'-control.csv',out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(trial,cams)),[])
    save('control.csv',out)
