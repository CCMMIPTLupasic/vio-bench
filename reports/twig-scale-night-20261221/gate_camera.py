"""Quartic IMU agreement control, with and without local contrast enhancement."""
from contrast_camera import observed_contrast,contrast_out
from tree_eval import *
import csv
dst3=Path('gate_camera');dst3.mkdir(exist_ok=True)
def camera(n,kind,use_clahe):
    tag='contrast' if use_clahe else 'plain'
    path=dst3/f'{n}-{kind}-{tag}.csv'
    if path.exists():return
    st=time.time()
    D,obs=setup(n);fb=D['fb']
    if kind=='clean':
        if use_clahe:
            data=np.load(dst/f'{n}-data.npz')
            obs=np.split(data['clahe'].astype(float),data['clahe_ends'][:-1])
            ref=np.load(dst/f'{n}-clahe.npz')
        else:ref=np.load(more/f'{n}.npz')
    elif use_clahe:
        obs=observed_contrast(n,kind,D)
        ref=np.load(contrast_out/f'{n}-{kind}.npz')
    else:
        _,obs=observed(n,kind);ref=np.load(dest/f'{n}-{kind}.npz')
    init,ok=initialize(D,obs)
    e.validate(init,ref['init'])
    s=stream(D);s.enable_stereo_guard(fb,limit=.2)
    y=[]
    with patch.object(ms,'supported',quartic):
        for i,x in enumerate(init):
            y.extend(s.push(x,x,pixel(n,i),lambda:obs[(i-2)//2]))
    a=dict(gt=reference(n),lever=np.zeros(3),live=init)
    rows=[]
    for mode,p in [('base',ref['base']),('guard',ref['guard']),('motion4',np.array(y))]:
        r=e.score(a,p);num,val=independent(a,p)
        assert num==r['paired'] and abs(r['ape']-val)<1.e-7
        rows.append(dict(route=n,kind=kind,features=tag,method=mode,invalid=int((~ok).sum()),**r))
    save(str(path),rows)
    print(time.strftime('%H:%M:%S'),n,kind,tag,round(time.time()-st,1),[round(float(r['ape']),3) for r in rows],flush=True)
if __name__=='__main__':
    stable_bias()
    for kind in sys.argv[1:] or scenarios:
        for n in (records+fresh if kind=='clean' else records):
            for flag in (False,True):
                if (dst3/'stop').exists():raise SystemExit()
                if kind!='clean' and flag and not (contrast_out/f'{n}-{kind}.csv').exists():
                    raise RuntimeError('First run contrast_camera.py')
                camera(n,kind,flag)
