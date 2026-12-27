"""Negative control. Keep the pair, shuffle the two noise scales together."""
import experiment as ex
from tools.native_joint import dual_noise
import numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
original=dual_noise.scales
def run(seed):
    rng=np.random.default_rng(seed)
    def shuffled(rows,pixel,kind):
        a,b=original(rows,pixel,kind)
        if kind!='empirical':return a,b
        code=3*rows[:,0]+rows[:,1]
        idx=np.arange(len(rows))
        for key in np.unique(code):
            mask=code==key
            idx[mask]=rng.permutation(idx[mask])
        return a[idx],b[idx]
    dual_noise.scales=shuffled
    # Separate output names to avoid overwriting the actual trajectories.
    import os
    root=Path.cwd()
    work=root/'shuffle'/str(seed)
    (work/'ct').mkdir(parents=True,exist_ok=True)
    for name in ['data','features']:
        if not (work/name).exists():(work/name).symlink_to(root/name,target_is_directory=True)
    os.chdir(work)
    try:
        rows=ex.task(('m3ed',['empirical','empirical_all'],'control'))
        return [dict(seed=seed,**r)for r in rows]
    finally:
        os.chdir(root)
        dual_noise.scales=original
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:
        ex.save('control',sum(pool.map(run,range(20)),[]))
