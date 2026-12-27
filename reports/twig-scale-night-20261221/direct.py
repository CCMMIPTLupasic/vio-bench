"""KLT surrogate. Counterfactual fixes at the depth-sample interface."""
from fresh import *
from coherent import trace
dst=Path('direct');dst.mkdir(exist_ok=True)
def corrections(t,f):
    out={};tr=[trace(t,f[k]) for k in ('all','pixel6')]
    for band,label in [(.30,'cautious'),(0.,'open')]:
        u,v=(np.sign(z[:,0])*np.maximum(0.,abs(z[:,0])-np.hypot(band,2*z[:,1])) for z in tr)
        dd=np.where(u*v>0.,np.sign(u)*np.minimum(abs(u),abs(v)),0.)
        out[label]=np.clip(dd,-1.5,1.5)
    out['lag']=np.r_[0.,out['open'][:-1]]
    for val in (0.,.5,1.,1.5,2.):out['fixed'+str(val)]=np.full(len(t),val-1.5)
    return out
def shift(v,b,fb):
    u=v.copy()
    if b==0:return u
    u[:,6]+=b/fb
    return u[(u[:,6]>2./fb)&(u[:,6]<1/.3)]
def test(n,kind):
    fn=dst/f'{n}-{kind}.csv'
    if fn.is_file():return
    st=time.time()
    D,obs=setup(n)
    if kind!='clean':
        _,obs=observed(n,kind)
    if n in fresh:
        fits={key:estimate(n,D,obs,dict(parallax=k)) for key,k in [('all',0.),('pixel6',6.)]}
        old=np.load(more/f'{n}.npz')
    else:
        fits=np.load('camera/'+n+'-'+kind+'.npz')
        old=np.load(dest/f'{n}-{kind}.npz')
    t=D['t'][2::2];fb=D['fb']
    changes=corrections(t,fits)
    changes['guard']=changes['fixed1.5']
    inputs={};streams={};paths={};status={}
    for tag,db in changes.items():
        updated=[shift(v,b,fb) for v,b in zip(obs,db)]
        init,ok=initialize(D,updated)
        inputs[tag]=(init,updated);streams[tag]=stream(D);paths[tag]=[];status[tag]=ok
    streams['guard'].enable_stereo_guard(fb,limit=.20)
    for i in range(len(D['t'])):
        image=pixel(n,i)
        for tag,s in streams.items():
            init,v=inputs[tag]
            paths[tag].extend(s.push(init[i],init[i],image,lambda:v[(i-2)//2]))
    paths={k:np.array(v) for k,v in paths.items()}
    for k,j in [('fixed1.5','base'),('guard','guard')]:e.validate(paths[k],old[j])
    a=dict(gt=reference(n),lever=np.zeros(3),live=paths['fixed1.5'])
    base=e.score(a,a['live'])['ape']
    rows=[]
    for tag,y in paths.items():
        m=e.score(a,y)
        rows.append(dict(route=n,kind=kind,tag=tag,missed=int((~status[tag]).sum()),**m,pct=100*(m['ape']/base-1)))
    save(str(fn),rows)
    print(time.strftime('%H:%M:%S'),n,kind,round(time.time()-st,1),[round(float(r['ape']),3) for r in rows],flush=True)
if __name__=='__main__':
    stable_bias()
    for kind in sys.argv[1:] or scenarios:
        for n in records:
            if (dst/'stop').exists():raise SystemExit()
            test(n,kind)
    for n in fresh:
        if (more/f'{n}.npz').exists():test(n,'clean')
