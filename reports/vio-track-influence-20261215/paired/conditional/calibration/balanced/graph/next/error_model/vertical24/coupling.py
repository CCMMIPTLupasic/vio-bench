"""A graph-scale continuity factor constrained by inertial velocity."""
from common_scale import *
def prior_extra(o,q,source,span,sigma,anchor,scheme='jump',scale_gain=None):
    t,ok,logr,sig,x=q
    l=x if source=='packet' else logr
    if scale_gain is not None:l=l+scale_gain
    # Increments of log s are linearized as ds. A constant graph scale cancels.
    g=np.diff(l)
    mask=ok[1:]&ok[:-1]
    uncertainty=np.sqrt(sig[:-1]**2+sig[1:]**2)
    if scheme=='jump':precision=mask/(sigma*sigma+uncertainty**2)
    elif scheme=='weak':precision=mask/(sigma*sigma+uncertainty**2)*(abs(g)>.015)
    elif scheme=='constant':precision=mask/sigma**2
    elif scheme=='cauchy':precision=mask/(sigma*sigma+g*g)
    else:raise KeyError(scheme)
    vel=o['v'];speed=norm(vel)
    if anchor:
        # Measure a persistent shift relative to old packets only.
        d=contrast(t,ok,l,span,20.,.015,'soft')
        # Account for the amount of evidence for rejecting a constant ratio.
        prior=ok*(speed>.15)/(anchor**2)
        return precision,g,prior,d
    return precision,g,np.zeros_like(l),np.zeros_like(l)
def corrected_history(a,o,c,q,source='packet',sigma=.03,span=1.,anchor=0.,scheme='jump',scale_gain=None):
    H,A,b=factors(a,o,c)
    precision,g,prior,d=prior_extra(o,q,source,span,sigma,anchor,scheme,scale_gain)
    direction=np.zeros(23);direction[3]=-1.;direction[10]=1.
    A+=precision[:,None,None]*np.outer(direction,direction)
    b-=(precision*g)[:,None]*direction
    # Add an observation per packet. End nodes occur once in each window.
    H[:,3,3]+=prior
    # Assemble linear RHS per local variable through the incoming edge.
    b[:,10]-=prior[1:]*d[1:]
    t=o['t'];valid=o['valid'];ends=t.searchsorted(t-c.span)
    out=np.zeros((len(t),5,7));start=0
    for j in range(len(t)):
        if not valid[j]:start=j+1;continue
        i=max(start,ends[j])
        if j-i<2:continue
        block=b[i:j]
        if anchor:
            block=block.copy();block[0,3]-=prior[i]*d[i]
        path,_=solve_window(H[i:j+1],A[i:j],block,c,history=True)
        k=min(len(path),5);out[j,:k]=path[::-1][:k]
    return out
def options():
    for src in ['graph','packet']:
        for sigma in [.005,.015,.03,.06]:
            for scheme in ['jump','weak','cauchy','constant']:
                yield f'{src}-{sigma:g}-{scheme}',dict(source=src,sigma=sigma,scheme=scheme)
        for anchor in [.03,.06,.12]:
            for span in [.6,1.5]:
                yield f'{src}-{anchor:g}-soft-{span:g}',dict(source=src,sigma=.03,anchor=anchor,span=span)
def run():
    rows=[]
    for v in ['main','wide','recentB']:
        for n in routes:
            a=load(n,v);q=quantities(a)
            y=corrected(a,'half');o=clipped(observations(a,y));c=Options(unc=2.)
            ref=aggregate(y,history(a,o,c,nlag=4)[0],4)
            rows.extend([evaluate(a,a['y'],'current'),evaluate(a,ref,'joint')])
            for name,cfg in options():
                h=corrected_history(a,o,c,q,**cfg)
                rows.append(evaluate(a,aggregate(y,h,4),name))
            print(n,v,flush=True)
            write('coupling.csv',rows)
if __name__=='__main__':run()
