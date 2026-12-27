"""Sensitivity analyses chosen after inspecting the first replay controls."""
from paired import *
import inspect,textwrap
from collections import deque
from contextlib import ExitStack
from bisect import insort
def estimate(span):
    src=textwrap.dedent(inspect.getsource(e.vw.VelocityWindow._estimate))
    token='node.time - 3.'
    assert src.count(token)==1
    ns=vars(e.vw).copy()
    exec(src.replace(token,'node.time - '+str(float(span))),ns)
    return ns['_estimate']
def run_extra(n):
    a=e.read(n)
    if n in e.routes[:6]:
        p,_,_=e.stream(a,'B0')
        e.validate(p,a['live'])
    rows=[]
    for tag in ['past','lag','short','long','norevise']:
        ref='C2' if tag in ['past','lag'] else 'B0'
        reference=np.load(e.out/(n+'-'+ref+'.npy'))
        e.validate(e.window(a,ref),reference) if tag in ['past','short'] else None
        baseline=e.score(a,reference)
        with ExitStack() as stack:
            if tag in ['past','lag']:
                hist=[]
                def causal(C,k):
                    P=e.control(C,k,'C2')
                    if C is not None:
                        sd=np.sqrt(P[3,3])
                        m=len(hist)
                        if m:
                            val=hist[-1] if tag=='lag' else (hist[(m-1)//2]+hist[m//2])/2
                            P[3,3]=val**2
                        if tag=='past':insort(hist,sd)
                        else:hist.append(sd)
                    return P
                stack.enter_context(patch.object(e.vw,'_prior',causal))
            elif tag in ['short','long']:
                stack.enter_context(patch.object(e.vw.VelocityWindow,'_estimate',estimate(1 if tag=='short' else 6)))
            else:
                orig=e.vw.VelocityWindow.__init__
                def init(self,*args,**kw):
                    orig(self,*args,**kw)
                    self.recent=deque(maxlen=0)
                stack.enter_context(patch.object(e.vw.VelocityWindow,'__init__',init))
            p=e.window(a,'replay')
        scores=e.score(a,p)
        paired,ape=independent(a,p)
        assert np.isfinite(p).all() and scores['paired']==paired and abs(scores['ape']-ape)<1e-8
        r=dict(route=n,tag=tag,ref=ref,**scores)
        for k in ['ape','along10','across10']:
            r['pct_'+k]=100*(scores[k]/baseline[k]-1)
        rows.append(r);np.save(dest/(n+'-'+tag+'.npy'),p)
        print(n,tag,'%.4f %.2f'%(ape,r['pct_ape']),flush=True)
    write(dest/(n+'-extra.csv'),rows)
    return rows
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        write(here/'causal.csv',sum(pool.map(run_extra,e.routes),[]))
