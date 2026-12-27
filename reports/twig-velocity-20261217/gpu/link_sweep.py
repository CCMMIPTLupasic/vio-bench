from contrast import *
def items(a):
    t,ok,logr,sig,x=quantities(a)
    for k,y in candidates(a):
        if k not in ('locked','middle-mild'):continue
        obs=clipped(observations(a,y));cfg=Options(unc=2.)
        for h in ['original','packet','graph','both','bridge','agreement','cross','rot']:
            if h=='original':
                out=complete(a,y)
                yield dict(parent=k,weight=0.,**evaluate(a,out,h))
                continue
            # Single additional log-increment prior. A sum of two quadratic
            # priors is equivalent to one prior on a weighted log ratio.
            for sigma in [.005,.015,.04]:
                mix=dict(packet=0.,graph=1.,both=.5,bridge=.25,agreement=.5,cross=.5,rot=.5)[h]
                l=(1.-mix)*x+mix*logr
                if h=='agreement':s2=sigma*sigma+np.diff(x-logr)**2
                elif h=='cross':s2=sigma*sigma+np.diff(x)**2
                elif h=='rot':s2=sigma*sigma+np.diff(logr)**2
                else:s2=sigma*sigma
                q=t,ok,l,sig,x
                history2=corrected_history(a,obs,cfg,q,source='graph',sigma=np.sqrt(s2),scheme='constant')
                out=aggregate(y,history2,4)
                yield dict(parent=k,weight=sigma,**evaluate(a,out,h))
        if k=='middle-mild':break
def sweep(n,v):
    if v=='main':a=source(root.parent,n)
    else:a=observe(raw(n,v));a.update(ds=n,variant=v)
    result=list(items(a))
    write('linktest-'+n+'-'+v+'.csv',result)
    print(n,v,'ok',flush=True)
if __name__=='__main__':
    cv2.setNumThreads(1)
    for n in routes:
        for v in ['main','wide']:sweep(n,v)
    for n in ('grass1','grass2','rough','sand','ponds','city'):sweep(n,'main')
