"""Prespecified clips. Extract KLT from pixels with the previous rig's stereo settings."""
from pathlib import Path
import time,os,json,sys
from functools import lru_cache
import fresh_run,optical
from signals import *
from clocks import FIX,delay,retime
from external.registered_depth import inverse_depth_prior
from external.sample import sample_maps
from rig import stereo_input,packet_scale
from transport import velocity,norm,rms
import cv2
cv2.setNumThreads(1)
NAMES=['easy2','sand2','road1','plaza']
FR=Path(os.environ.get('TWIG_HELD','external/frames'))
def load_pixels(n,folder=FR,limit=None):
    p=folder/n;D=dict(np.load(p/'imu.npz'));fb=float(D['fb'])
    settings=dict(ndisp=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,min_valid_disparity=.5)
    matcher=stereo_input.matcher(settings)
    @lru_cache(maxsize=3)
    def image(k):
        x=cv2.imread(str(p/f'{k:05d}-0.png'),0)
        if x is None:raise FileNotFoundError(k)
        return x
    def depth(k):
        disp=matcher.compute(image(k),cv2.imread(str(p/f'{k:05d}-1.png'),0))
        z=stereo_input.metric_depth(disp,fb)
        rho,w=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        val=w>0;corrected=rho[val].astype(float)+1.5/fb
        keep=(corrected>2/fb)&(corrected<1/.3)
        rho[val]=np.where(keep,corrected,0);w[val]=np.where(keep,w[val],0)
        return rho,w
    observer=packet_scale.packet_observer(image,depth,sample_maps)
    t=D.pop('clock');t=t[:limit] if limit else t
    obs=[observer(i)for i in range(0,len(t)-2,2)]
    return dict(D,t=t[:len(obs)*2+1],rows=np.vstack(obs).astype(np.float32),cut=np.cumsum(list(map(len,obs))))
def check():
    for n in ('long','spot_easy'):
        d=load_pixels(n,Path('../twig-scale-night-20261221/frames'),11)
        a=data(n);end=d['cut'][-1]
        np.testing.assert_array_equal(a['cut'][:5],d['cut'])
        np.testing.assert_allclose(d['rows'],a['rows'][:end],atol=1.e-6)
    print('Original KLT rows reproduced from images.',flush=True)
def get(n):
    path=Path(f'held/{n}-data.npz')
    if not path.exists():
        a=load_pixels(n);np.savez_compressed(path,**a)
    return dict(np.load(path))
def run(n):
    directory=FR/n
    optical.data=get
    optical.process(n)
    a=get(n);t=a['t'];s=a['stamps'];w=a['rates']
    pnp=np.load(f'optical/{n}.npz')['pnp'][:,:3]
    lag=delay(t,s,w,pnp)
    np.save('held/'+n+'-clock.npy',lag)
    def adjust(d):d['stamps'],d['rates'],d['acc']=retime(t,s,w,d['acc'],lag[:,0])
    fresh_run.FRAMES=FR
    gt=np.load(directory/'reference.npz')['gt']
    fresh_run.data=lambda name:dict(get(name),gt=gt)
    q=Slerp(gt[:,0],R.from_quat(gt[:,4:]))(t.clip(gt[0,0],gt[-1,0]))
    p=np.stack([np.interp(t,gt[:,0],c)for c in gt[:,1:4].T],axis=1)
    true_step=q[:-1].inv().apply(np.diff(p,axis=0))
    valid=(t[:-1]>=gt[0,0])&(t[1:]<=gt[-1,0])
    rows=[];paths={}
    for arm,d,fn in [('base',0,None),('online',0,adjust),('image',FIX,None),('reverse',-FIX,None)]:
        row=fresh_run.fresh(n,arm,d,savepath='held',perturb=fn)
        h=dict(np.load('held/'+n+'-'+arm+'.npz'));paths[arm]=h
        valid&=h['valid']
        assert row['poses']==len(t)
        rows.append(row)
    for r in rows:
        h=paths[r['model']]
        r.update(step_rmse_mm=1000*rms(norm((velocity(h['init'])-true_step)[valid])),usable=valid.sum(),end_ms=lag[-1,0]*1000,pct=100*(r['ape']/rows[0]['ape']-1))
        assert r['paired']==rows[0]['paired']
    save('held/'+n+'.csv',rows)
if __name__=='__main__':
    Path('held').mkdir(exist_ok=True)
    if 'check'in sys.argv:check();sys.exit()
    start=time.monotonic()
    while True:
        pending=[n for n in NAMES if not Path('held/'+n+'.csv').exists()]
        if not pending:break
        for n in pending:
            if (FR/n/'metadata.json').exists():run(n)
        if 'monitor'not in sys.argv or time.monotonic()-start>6*3600:break
        time.sleep(20)
    rows=sum([read('held/'+n+'.csv') for n in NAMES if Path('held/'+n+'.csv').exists()],[])
    if rows:save('held.csv',rows)
