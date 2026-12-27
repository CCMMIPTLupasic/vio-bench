"""Plug-in comparison on the prior synchronized KLT branch only."""
from inputs import *
from unittest.mock import patch
from functools import lru_cache
from rig import motion_bias,joint_packet
from signals import score,independent
with cwd(P):
    from fresh_run import streaming,TUNING

from clock_model import delay
OUT=Path('reweighted');OUT.mkdir(exist_ok=True)
def params():
    row=next(r for r in read('conditional.csv') if r['scene']=='all'and r['model']=='both')
    return [float(row[k])for k in ('intercept','photo','fb','nu')]
def scale(back,photo,theta):
    a,b,c,v=theta
    s=np.exp(a+b*np.log1p(photo)+c*np.log1p(100*back))
    return s,(1+1/(v*s*s))**(-v*.5)
def features(n,a,blocks):
    f=OUT/(n+'-obs.npy')
    if f.exists():return np.load(f)
    img=lru_cache(3)(lambda i:frame(n,i))
    out=[]
    for k,g in enumerate(blocks):
        extra=np.full((len(g),2),np.nan)
        for i,j in [(0,1),(1,0),(1,2),(2,1)]:
            use=(g[:,0]==i)&(g[:,1]==j)
            if not use.any():continue
            u=g[use,2:4]
            v,b,h,ok=track(img(2*k+i),img(2*k+j),u)
            assert np.all(ok) and np.max(norm(v-g[use,4:6]))<.01
            extra[use]=np.c_[b,h]
        assert np.isfinite(extra).all()
        out.append(extra)
    y=np.vstack(out).astype('float32');np.save(f,y);return y
def one(n):
    config=params()
    a=obs(n);t=a['t'];s=a['stamps'];w=a['rates']
    blocks=np.split(a['rows'].astype(float),a['cut'][:-1])
    h=stored_from(n)
    init=h['init'];corr=np.load(P/f'bias_obs/{n}-online.npy')
    trace=delay(t,s,w,np.load(P/f'optical/{n}.npz')['pnp'][:,:3])[:,0]
    st,w,acc=retime(t,s,w,a['acc'],trace)
    extra=features(n,a,blocks)
    sigma,prob=scale(*extra.T,config)
    orig=joint_packet._ray_weights
    def measure(i,j,K,g,v):
        assert j==i+2 and not np.isinf(corr[i]).any()
        return corr[i].copy()if np.isfinite(corr[i]).all()else None
    results=[];paths={}
    for mode in ('base','soft','invscale'):
        modifier={'base':np.ones_like(sigma),'soft':1-prob,'invscale':1/sigma**2}[mode]
        factors=np.split(modifier.astype(float),a['cut'][:-1])
        def refine(rows,K,power):
            weights=orig(rows,K,power)
            if mode=='base':return weights
            lookup={r.tobytes():q for r,q in zip(blocks[packet],factors[packet])}
            u=np.array([lookup[r.tobytes()] for r in rows])
            y=weights*u
            return y/y.mean()
        model=streaming.PoseStream(a['T'],a['K'],st,w,acc,tuning=TUNING)
        out=[]
        with patch.object(motion_bias,'image_correction',measure),patch.object(joint_packet,'_ray_weights',refine):
            for i,z in enumerate(init):
                packet=(i-2)//2
                out.extend(model.push(z,z,i,lambda:blocks[packet]))
        path=np.array(out)
        if mode=='base':np.testing.assert_allclose(path,h['base'],atol=1.e-6,rtol=0.)
        extra_ref=dict(live=init,gt=a['gt'],lever=np.zeros(3))
        m=score(extra_ref,path);k,ape=independent(extra_ref,path)
        assert k==m['paired']and abs(m['ape']-ape)<1e-6
        results.append(dict(route=n,model=mode,**m))
        paths[mode]=path
    for r in results:
        assert r['paired']==results[0]['paired']
        r['pct']=100*(r['ape']/results[0]['ape']-1)
    print(n,[(r['model'],round(r['ape'],4),round(r['pct'],2))for r in results],flush=True)
    save(OUT/(n+'.csv'),results)
    np.savez_compressed(OUT/(n+'.npz'),**paths)
    return results
def stored_from(n):
    return dict(np.load(P/('held' if n in NEW else 'sensitivity')/(n+'-online.npz')))
if __name__=='__main__':
    rows=[]
    for n in GT:
        file=OUT/(n+'.csv')
        rows.extend(read(file) if file.exists() else one(n))
    save('ape.csv',rows)
