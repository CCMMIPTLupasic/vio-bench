from shape import *
from scipy.special import erf
def evaluate(n):
    a=load(n); c=dict(np.load(ROOT/f'cache/{n}.npz'))
    d=signals(c,1.)
    # Recover the unregularised precision from shrinkage (also handles zero evidence).
    frac=np.divide(d['shrunk'],d['avg'],out=np.zeros_like(d['avg']),where=d['avg']!=0.)
    H=400*frac/(1.-frac)
    avg=d['avg']
    result=[]
    for mode in ('ratio_odds','ratio_prob','ratio_limit','ratio_direct','ratio_veto'):
        def rule(i,s):
            k=avg[i]
            if mode=='ratio_direct':
                return np.clip(np.expm1(k),-.2,.2)
            if k*s<=0:return 0.
            if mode=='ratio_odds':
                g=np.log1p(s)
                return s*max(0.,np.tanh(H[i]*(2*g*k-g*g)/4))
            if mode=='ratio_prob':
                return s*erf(abs(k)*np.sqrt(H[i]/2))
            if mode=='ratio_limit':
                return np.sign(s)*min(abs(s),abs(np.expm1(k)))
            if mode=='ratio_veto':
                return policy({'same':d['b']},'same')(i,s)
        p,_=replay(n,a,rule);r=e.score(a,p); m,u=independent(a,p)
        assert r['paired']==m and abs(r['ape']-u)<1.e-6
        result.append(dict(route=n,model=mode,**r));print(n,mode,round(r['ape'],5),flush=True)
    return result
if __name__=='__main__':
    out=[]
    for n in cams:
        out.extend(evaluate(n));save('ratio-ape.csv',out)
