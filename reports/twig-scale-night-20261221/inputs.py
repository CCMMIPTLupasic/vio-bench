"""Observations independent of the reference trajectory."""
from pathlib import Path
import numpy as np,sys,json,time,cv2,io,zipfile
from functools import lru_cache
from registered_depth import inverse_depth_prior
from sample import sample_maps
from experiment_offset import e,load,cal,root,sequence,archived
from tools.native_joint import stereo_input,packet_scale
sys.path.insert(0,str(cal))
from metric_offset import solve_pair
from bias_tracks import relative_rotation
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1)
cams={'m3ed':(63.45581447888104,1.5),'ponds':(63.45581447888104,1.5),'sand':(63.45581447888104,1.5),'city':(63.49531020162751,1.5),
      'summer':(29.44903153350192,0.),'winter':(29.44903153350192,0.),'rosario':(41.4640317848221,0.)}
settings=dict(ndisp=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,min_valid_disparity=.5)
folder=Path('signals')
folder.mkdir(exist_ok=True)
def source(n,limit=None):
    if n in e.routes[:6]:
        a=e.read(n)
        return a['K'],a['T'],a['stamps'],a['rates'],a['head'][:,0],lambda k:a['obs'][k].astype(float) if k in a['obs'] else np.empty((0,7))
    p=Path('frames')/n
    data=dict(np.load(p/'imu.npz'))
    fb,offset=cams[n]
    assert np.isclose(data['fb'],fb)
    if n in ('ponds','sand','city'):
        a=e.read(n)
        np.testing.assert_allclose(data['clock'],a['head'][:,0],rtol=0,atol=1.e-7)
        np.testing.assert_allclose(data['K'],a['K'],rtol=0,atol=1.e-9)
        np.testing.assert_allclose(data['T'],a['T'],rtol=0,atol=1.e-9)
        if limit is None:
            assert json.loads((p/'hashes.json').read_text())==json.loads(Path(n+'-input.json').read_text())['cam_hashes']
    engine=stereo_input.matcher(settings)
    @lru_cache(maxsize=3)
    def image(k):
        x=cv2.imread(str(p/f'{k:05d}-0.png'),0)
        if x is None:raise FileNotFoundError(k)
        return x
    def depth(k):
        d=engine.compute(image(k),cv2.imread(str(p/f'{k:05d}-1.png'),0))
        z=stereo_input.metric_depth(d,fb)
        rho,w=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        val=w>0
        corrected=rho[val].astype(float)+offset/fb
        keep=(corrected>2/fb)&(corrected<1/.3)
        rho[val]=np.where(keep,corrected,0);w[val]=np.where(keep,w[val],0)
        return rho,w
    return data['K'],data['T'],data['stamps'],data['rates'],data['clock'],packet_scale.packet_observer(image,depth,sample_maps)

def read(n):
    z=dict(np.load(folder/(n+'-obs.npz')))
    rows=z.pop('rows').astype(float)
    return z,np.split(rows,z.pop('cut')[:-1])
def record(n,limit=None):
    K,T,stamps,rates,t,observe=source(n,limit)
    obs=[];t0=time.time()
    for i in range(0,min(len(t)-2,2*limit if limit else len(t)),2):
        obs.append(observe(i))
    D=dict(K=K,T=T,stamps=stamps,rates=rates,t=t[:len(obs)*2+1])
    if limit is None:
        np.savez_compressed(folder/(n+'-obs.npz'),**D,rows=np.vstack(obs).astype(np.float32),cut=np.cumsum(list(map(len,obs))))
    print(n,len(obs),sum(map(len,obs)),round(time.time()-t0,1),'s',flush=True)
    return D,obs
def pairs(rows,clock,stamps,rates,T,K):
    for j in (0,1):
        R=relative_rotation(clock[j],clock[j+1],stamps,rates,T)
        for i,k,r in ((j,j+1,R),(j+1,j,None if R is None else R.T)):
            v=rows[(rows[:,0]==i)&(rows[:,1]==k)]
            yield v,r
def analyze(n,D,obs,adjust=False):
    fb,b0=cams[n];K=D['K']
    out=[]
    for i,rows in enumerate(obs):
        tc=D['t'][i*2:i*2+3]; a=[]
        for v,r in pairs(rows,tc,D['stamps'],D['rates'],D['T'],K):
            d=v[:,6]*fb-b0
            value=None if r is None else solve_pair(v[:,2:4],v[:,4:6],d,K,r,correct_rotation=adjust)
            if value is None:a.append([-99.,0.,0.,0.,0.]);continue
            rays=(v[:,2:4]-K[:2,2])/np.diag(K)[:2]
            proj=rays@r[:,:2].T+r[:,2]
            z=(proj[:,:2]*np.diag(K)[:2]-proj[:,2:]*(v[:,4:6]-K[:2,2]))
            good=np.linalg.norm(z,axis=1)>6
            a.append([*value,np.median(d[good])+b0,np.sum(good),Rotation.from_matrix(r).magnitude()])
        out.append(a)
    return np.array(out)
def build(n,limit=None):
    if limit:D,obs=record(n,limit)
    else:
        if not (folder/(n+'-obs.npz')).exists():record(n)
        D,obs=read(n)
    out={}
    for key in ('fixed','rot'):
        values=analyze(n,D,obs,key=='rot')
        out[key]=values
        if key=='fixed' and n in ('ponds','sand','city','m3ed'):
            z=archived(n)[:len(obs)]
            u=values[:,:,0]
            m=(u>-90)&(z[:,5:]>-90)
            print(n,'delta count',np.percentile(np.array(list(map(len,obs)))-z[:,4],[0,50,100]),'valid differences',((u>-90)!=(z[:,5:]>-90)).sum(),'valid',m.sum(),'offset abs delta',np.percentile(abs(u[m]-z[:,5:][m]),[50,90,99,100]) if m.any() else '-',flush=True)
        print(n,key,'successes',(values[:,:,0]>-90).sum(),flush=True)
    if limit is None:np.savez_compressed(folder/(n+'-pairs.npz'),t=D['t'][2::2],**out)
if __name__=='__main__':
    for n in sys.argv[1:]:build(n)
