"""Extract causal measurements from the identical frozen TWIG inputs. No GT."""
from pathlib import Path
import numpy as np
from check_innovation import OLD,cache,cams,load
ROOT=Path(__file__).resolve().parent
NOISE=ROOT.parent/'twig-noise-20261221'
SAMPLES=ROOT/'data';SAMPLES.mkdir(exist_ok=True)
def vibration(times,y):
    # Median vector norm of the central sample minus its linear interpolant.
    dt=np.diff(times);frac=(dt[:-1]/(dt[1:]+dt[:-1]))[:,None]
    dev=y[1:-1]-(1-frac)*y[:-2]-frac*y[2:]
    return np.median(np.linalg.norm(dev,axis=1))
def features(edges,velocity,ta,acc,tg,gyro,rows,fb):
    out=[]
    for i,(l,r) in enumerate(zip(edges,edges[1:])):
        la,ra=ta.searchsorted([l,r]);lg,rg=tg.searchsorted([l,r])
        a=acc[la:ra];g=gyro[lg:rg]
        assert min(len(a),len(g))>=3 and max(ta[ra-1],tg[rg-1])<r
        speed=np.linalg.norm(velocity[i]);turn=np.linalg.norm(np.mean(g,0))
        excite=abs(np.linalg.norm(np.mean(a,0))-9.81)
        av=vibration(ta[la:ra],a);gv=vibration(tg[lg:rg],g)
        rho=rows[i][:,6];rho=rho[np.isfinite(rho)&(rho>0)]
        if len(rho):
            lo,mid,hi=np.percentile(rho,[25,50,75])
            dist=1/mid;spread=(hi-lo)/mid
        else:dist=spread=0.
        out.append([speed,turn,excite,av,gv,dist,spread,len(rho)])
    return np.array(out)
def build(n):
    d=dict(np.load(cache/f'{n}.npz'));a=load(n);o=dict(np.load(OLD/f'signals/{n}-obs.npz'))
    edges=d['edges'];N=len(edges)-1
    np.testing.assert_allclose(edges,o['t'][:2*N+1:2],atol=1.e-6,rtol=0)
    rows=np.split(o['rows'],o['cut'][:-1]);raw=features(edges,d['v'],a['stamps'],a['acc'],o['stamps'],o['rates'],rows,cams[n][0])
    for stop in (N//3,2*N//3):
        ta=a['stamps'].searchsorted(edges[stop]);tg=o['stamps'].searchsorted(edges[stop])
        short=features(edges[:stop+1],d['v'][:stop],a['stamps'][:ta],a['acc'][:ta],o['stamps'][:tg],o['rates'][:tg],rows[:stop],cams[n][0])
        np.testing.assert_array_equal(raw[:stop],short)
    noise=dict(np.load(NOISE/'samples'/f'{n}-noise.npz'));tt=d['t']-edges[0]
    out=dict(raw=raw,t=tt,edges=edges-edges[0])
    for name in ['rotation','velocity','innovation','KLT','gyro_hf','acc_hf']:
        axes='-' if name=='innovation' else ('xy' if name=='KLT' else 'xyz')
        data=[noise[name+'_'+k] for k in axes]
        t=data[0][:,0];y=np.stack([m[:,1] for m in data],1)
        if name in ('rotation','velocity','innovation'):
            idx=np.searchsorted(tt,t-1.e-6)
            np.testing.assert_allclose(t,tt[idx],atol=1e-6,rtol=0)
        else:
            idx=np.searchsorted(out['edges'][1:],t-1.e-6)
            # KLT and fast IMU statistics predicted from previous packet to avoid self-measurement.
            idx=idx-1;ok=(idx>=0)&(idx<N-1);idx=idx[ok];y=y[ok]
        if name=='velocity':y=y/(.12*np.sqrt(tt[idx]-tt[idx-1]))[:,None]
        if name=='rotation':y=y/.0015
        if name=='innovation':y=y/100.
        out[name]=y;out[name+'_idx']=idx
    assert np.isfinite(raw).all()
    np.savez_compressed(SAMPLES/f'{n}.npz',**out)
    print(n,N,np.round(np.median(raw,axis=0),4),flush=True)
if __name__=='__main__':
    for n in cams:build(n)
