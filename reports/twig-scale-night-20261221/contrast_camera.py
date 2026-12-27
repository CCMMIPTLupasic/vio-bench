"""Measure effect of contrast at the tracker under the same right-image perturbations."""
from feature import *
from camera_trials import modify
import inspect
contrast_out=Path('contrast_camera');contrast_out.mkdir(exist_ok=True)
def observed_contrast(n,kind,D):
    src=inspect.getsource(entry).replace('def entry(D,n):','def stage(D,n,kind):')
    src=src.replace('        z=stereo_input.metric_depth','        right=modify(right,D["K"],kind,i/(len(D["t"])-1))\n        z=stereo_input.metric_depth')
    src=src.replace("('base','low','clahe','grid')","('clahe',)")
    env=globals().copy();exec(src,env)
    frame=env['stage'](D,n,kind);obs=[]
    for k in range(0,len(D['t'])-2,2):
        images=[frame(k+i)['clahe'] for i in range(3)]
        packet=[]
        for i,j in [(0,1),(1,0),(1,2),(2,1)]:
            x,u,d=images[i]
            packet.append(packet_scale.track_rows(x,images[j][0],u,d,i,j))
        obs.append(np.vstack(packet).astype(np.float32).astype(float))
    return obs
def case(n,kind):
    fn=contrast_out/f'{n}-{kind}.csv'
    if fn.is_file():return
    st=time.time()
    D,_=setup(n);obs=observed_contrast(n,kind,D)
    if kind=='clean':
        z=np.load(dst/f'{n}-data.npz')
        np.testing.assert_array_equal(np.vstack(obs),z['clahe'])
    runner=type(rates)(rates.__code__,dict(globals(),dst=contrast_out))
    rows=runner(n,kind,D,obs)
    if kind=='clean':
        for k in ('base','guard'):
            e.validate(np.load(contrast_out/f'{n}-{kind}.npz')[k],np.load(dst/f'{n}-clahe.npz')[k])
    save(str(fn),rows)
    print(time.strftime('%H:%M:%S'),n,kind,round(time.time()-st,2),flush=True)
if __name__=='__main__':
    stable_bias()
    for kind in sys.argv[1:] or scenarios:
        for n in records:
            if (contrast_out/'stop').exists():raise SystemExit()
            case(n,kind)
