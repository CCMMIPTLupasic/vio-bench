"""Perturb right camera images before stereo and refresh KLT support.

Rotation is in pixels at the focal length. Positive horizontal shift makes
disparities smaller. Radial terms include the perspective effect of rotation.
The left camera and the ground-truth poses are untouched.
"""
from local_eval import *
import traceback
from datetime import datetime
import hashlib
dest=Path('camera')
dest.mkdir(exist_ok=True)
scenarios=['clean','horizontal_plus','horizontal_minus','yaw_plus','yaw_minus','pitch_plus','pitch_minus','ramp_plus','ramp_minus','blur','gain','wave']
def modify(right,K,kind,x):
    val=-1 if kind.endswith('minus') else 1
    if kind=='clean':return right
    if kind=='blur':return cv2.GaussianBlur(right,(7,7),1.5)
    if kind=='gain':return np.clip(.72*right+18,0,255).astype(np.uint8)
    if kind.startswith('horizontal'):
        M=np.eye(3);M[0,2]=val*.75
    else:
        ang=.75*val
        if kind.startswith('ramp'):ang*=1.-2.*x
        if kind=='wave':ang*=np.sin(2*np.pi*x)
        axis=np.array([1.,0.,0.]) if kind.startswith('pitch') else np.array([0.,1.,0.])
        M=K@Rotation.from_rotvec(ang*axis/K[0,0]).as_matrix()@np.linalg.inv(K)
    return cv2.warpPerspective(right,M,right.shape[::-1],flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def observed(n,kind):
    p=Path('frames')/n;D=dict(np.load(p/'imu.npz'))
    K=D['K'];fb=float(D['fb'])
    cams[n]=(fb,1.5)
    D['t']=D['clock'];t=D['t'];engine=stereo_input.matcher(settings)
    @lru_cache(maxsize=3)
    def image(k):return cv2.imread(str(p/f'{k:05d}-0.png'),0)
    def depth(k):
        right=cv2.imread(str(p/f'{k:05d}-1.png'),0)
        right=modify(right,K,kind,k/(len(t)-1))
        z=stereo_input.metric_depth(engine.compute(image(k),right),fb)
        rho,w=inverse_depth_prior(z,z_min=.3,z_max=fb/2,sigma_abs_m=.03,sigma_rel=.02,max_precision=1e6,noise_model='disparity',sigma_disp_px=.5,stereo_fb=fb)
        m=w>0
        rho[m]=(rho[m].astype(float)+1.5/fb)
        invalid=(rho<=2/fb)|(rho>=1/.3)
        rho[invalid]=0.;w[invalid]=0.
        return rho,w
    observe=packet_scale.packet_observer(image,depth,sample_maps)
    obs=[observe(i).astype(np.float32).astype(float) for i in range(0,len(t)-2,2)]
    D['t']=t[:2*len(obs)+1]
    return D,obs
def process_camera(n,kind):
    p=Path('frames')/n
    path=dest/f'{n}-{kind}.npz'
    if path.exists():return
    start=time.time()
    if kind=='clean':
        D,obs=read(n)
        if n not in cams:cams[n]=(float(np.load(p/'imu.npz')['fb']),1.5)
        f=dict(np.load(folder/(n+'-fit.npz')))
        raw=np.load(folder/(n+'-pairs.npz'))['fixed'][:,:,0]
    else:
        D,obs=observed(n,kind)
        f=dict(t=D['t'][2::2],all=estimate(n,D,obs,{}),pixel6=estimate(n,D,obs,dict(parallax=6.)))
        raw=analyze(n,D,obs)[:,:,0]
    old=filter_trace(np.c_[f['t'],raw],Settings(mode='soft',response=.2))[:,2]
    mods=dict(base=old*0.,old=old,dual=dual(f['t'],f,Guard())[:,2],paired=dual(f['t'],f,Guard(paired=True))[:,2])
    lengths=increments(D,obs)
    g=np.load(p/'reference.npz')['gt'] if n in ('long','penno') else load(n)['gt']
    ref=gt_steps(D,g)
    stats=list(intervals(n,D,lengths,ref,mods))
    save(str(path.with_suffix('.csv')),stats)
    temp=path.with_suffix('.tmp')
    with temp.open('wb') as h:
        np.savez_compressed(h,**f,length=lengths,ref=ref,raw=raw,**mods,tracks=np.array(list(map(len,obs))))
    temp.replace(path)
    print(time.strftime('%H:%M:%S'),n,kind,len(obs),sum(r['accepted'] for r in stats),round(time.time()-start,1),flush=True)
if __name__=='__main__':
    todo=[(n,k) for k in scenarios for n in ('sand','long','ponds','penno','city')]
    deadline=time.time()+9*3600
    while todo and time.time()<deadline:
        progressed=False
        for n,k in todo.copy():
            if not (folder/(n+'-fit.npz')).exists():continue
            if (dest/'stop').exists():raise SystemExit()
            try:process_camera(n,k)
            except Exception:
                traceback.print_exc()
                raise
            todo.remove((n,k));progressed=True
        if not progressed:time.sleep(60)
