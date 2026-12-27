"""Perturb saved disparities and re-fit stereo. Simulate scale effect on
incoming steps. Evaluate only settled, non-extrapolated packet endpoints."""
from validate_innov import *
def perturb(n,d,sign):
    o=dict(np.load(OLD/f'signals/{n}-obs.npz'))
    rows=np.split(o['rows'].astype(float),o['cut'][:-1])
    N=len(d['t']);j=N//2
    new_fit={key:np.full((N,4,7),np.nan) for key in ('all','pixel6')}
    fb=cams[n][0];factor=np.ones(N)
    for k in range(N):
        step=sign*.50*(1 if k>=j else -1)
        L=rows[k]
        pix=L[:,6]*fb
        valid=np.isfinite(pix)&(pix>0)&(pix+step>0)
        if not valid.any():continue
        # The same relative depth error is applied to both component steps.
        factor[k]=np.median(pix[valid]/(pix[valid]+step))
        for i in [0,1]:
            R=ms.camera_rotation(*o['t'][2*k+i:2*k+i+2],o['stamps'],o['rates'],o['T'])
            if R is None:continue
            for jdir,(s,t,r) in enumerate([(i,i+1,R),(i+1,i,R.T)]):
                ok=(L[:,0]==s)&(L[:,1]==t)&valid
                q=L[ok]
                for key,limit in [('all',0.),('pixel6',6.)]:
                    val=ms.fit(q[:,2:4],q[:,4:6],pix[ok]+step,o['K'],r,parallax=limit)
                    if val is not None:new_fit[key][k,2*i+jdir]=val
    poses=d['poses'].copy()
    increments=np.diff(poses[:,1:4],axis=0)*np.repeat(factor,2)[:,None]
    poses[1:,1:4]=poses[0,1:4]+increments.cumsum(0)
    v=d['v']*factor[:,None]
    s=optical(d['edges'][1:],new_fit)
    return dict(**s,poses=poses,z=motion(d['t'],v,d['f']),factor=factor)

def injection(n):
    a=load(n); d=dict(np.load(cache/f'{n}.npz'))
    out=[]
    for sign in [0,-1,1]:
        path=traces/f'perturbed-{n}-{sign}.npz'
        if sign==0:o=d
        elif path.exists():o=dict(np.load(path))
        else:
            o=perturb(n,d,sign); np.savez_compressed(path,**o)
        s=depth(o)
        sub=[]
        for model,tr in estimate_all(o['z'],o['h'],models).items():
            with patch.object(e,'publish',lambda a,y:y[::2]):
                p=replay_cached(a,o,tr[:,0],s)
            assert np.array_equal(p[:,0],d['edges'])
            view={**a,'live':p}
            r=e.score(view,p); m,u=independent(view,p)
            assert r['paired']==m and abs(r['ape']-u)<1.e-6
            out.append(dict(route=n,model=model,after_px=.5*sign,**r))
            sub.append(round(r['ape'],4))
        print(n,sign,sub,flush=True)
    save(str(traces/f'injected-{n}.csv'),out)
    return out
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        out=sum(list(pool.map(injection,['sand','ponds','m3ed','city','summer','winter','rosario'])),[])
    save('injected.csv',out)
