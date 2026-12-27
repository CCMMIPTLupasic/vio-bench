from models import *
from protected import replay_curve
from trajectory import trial
from transfer import stream,peer
from score import score
import cv2,sys

def evaluate(n,variant):
    a=load(n,variant)
    obs=graph(a)
    results=[];history=[]
    ref=np.load(folder.parent/(n+'-'+variant+'-checked.npz'))
    def collect(label,model,p,y,clipped=0):
        for key,z in [('p',p),('y',y)]:
            np.testing.assert_array_equal(z[:,0],ref[key][:,0])
            assert np.isfinite(z).all()
        r,trace=score(n,a,p,y)
        results.append(dict(ds=n,variant=variant,run=label,model=model,clipped=clipped,**r))
        print(n,variant,label,model,*[round(r[f],6) for f in ('ape','end')],flush=True)
        np.savez_compressed(folder/f'{n}-{variant}-{label}-{model}.npz',trace=trace)
    collect('control','checked',ref['p'],ref['y'])
    for gate,kind in [(True,'signed'),(False,'signed'),(False,'linear'),(False,'quad')]:
        tag='gated' if gate else 'forced'
        p,y,h,events,used=replay_curve(a,kind,gate)
        np.testing.assert_allclose(h[:,-1],ref['h'][:,-1],atol=1.e-7,rtol=0.)
        if gate and not np.any(h[:,-1]):
            np.testing.assert_allclose(p,ref['p'],atol=2.e-7,rtol=0.)
        for t,ok,b,k,q in events:
            history.append(dict(ds=n,variant=variant,run=tag,model=kind,t=t,accepted=int(ok),b=b,k=k,q=q))
        collect(tag,kind,p,y,int(np.count_nonzero(abs(used[:,2])>.10)))
    for mode in ('raw','after_bias'):
        p,y,_,_=trial(a,obs,'signed',mode)
        collect(mode,'signed',p,y)
    if n in peer:
        b=load(peer[n],'main')
        assert all(np.array_equal(a[z],b[z]) for z in ('K','T'))
        source=[graph(b),pnp(b,peer[n])]
        c=np.mean([solve(*x[:,2:].T,'signed') for x in source],axis=0)
        p,y,h=stream(a,c,'signed')
        collect('transfer','signed',p,y)
        history.append(dict(ds=n,variant=variant,run='transfer',model='signed',t=0,accepted=1,b=c[0],k=c[1],q=c[2]))
    write(n+'-'+variant+'-results.csv',results)
    write(n+'-'+variant+'-events.csv',history)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for v in ['main','wide']:evaluate(sys.argv[1],v)
