"""Verification on other switch times, magnitudes, and a 6 s linear ramp.
GT only enters offline endpoint scoring on windows with known target signs.
"""
from validate_innov import *
def dataset(n):
    d=dict(np.load(cache/f'{n}.npz'));N=len(d['t']);out=[];ref=[]
    origin=d['edges'][0]; edges=d['edges']-origin
    blocks=[r for r in csv.DictReader(open(ROOT/'blocks.csv')) if r['route']==n]
    for frac in (.25,.4,.6):
        j=int(frac*N); t=edges[1:]-edges[j]
        assert t[-1]>=45
        for sign in (-1,1):
            for ramp,mag in [(0,.05),(0,.1),(0,.15),(6,.1)]:
                u=np.clip((t-np.diff(edges)*.5)/ramp,0.,1.) if ramp else (t>0)
                v=(1+mag*sign*(1-2*u))[:,None]*d['v']
                z=motion(d['t'],v,d['f'])
                variant=estimate_all(z,d['h'],models)
                for key,tr in variant.items():
                    b=tr[:,0];post=(t>0)&(t<=45.+1.e-6); pre=(t>=-6)&(t<=0)
                    r=dict(route=n,model=key,frac=frac,mag=mag,sign=sign,ramp=ramp,
                        started=int(np.all(b[j-3:j]*sign<0)),before=float(np.mean(b[pre]*sign<0)),
                        by45=int(np.all(b[post][-3:]*sign>0)),by45strong=int(np.all(b[post][-3:]*sign>.005)),
                        seconds=delay(b,t,sign),strong=delay(b,t,sign,.005),right_share=np.mean(b[post]*sign>0))
                    out.append(r)
                    for a in blocks:
                        start,end,goal=[float(a[k]) for k in ('start','end','needed')]
                        if start<edges[j]+ramp-1e-6 or end>edges[j]+45+1e-6:continue
                        if abs(goal)>=mag:continue
                        # Both injections have opposite true signs on the same GT interval.
                        target=(1+goal)/(1-sign*mag)-1
                        assert target*sign>0
                        k=np.argmin(abs(edges[1:]-end))
                        ref.append(dict(route=n,model=key,frac=frac,mag=mag,sign=sign,ramp=ramp,
                            time=end-edges[j],target=target,response=b[k],correct=int(b[k]*sign>0),
                            strong=int(b[k]*sign>.005),wrong_strong=int(b[k]*sign<-.005)))
    print(n,len(out),len(ref),flush=True)
    return out,ref
if __name__=='__main__':
    with ProcessPoolExecutor(max_workers=2) as pool:
        result=list(pool.map(dataset,cams))
    save('controls.csv',sum((v[0] for v in result),[]))
    save('known_sign.csv',sum((v[1] for v in result),[]))
