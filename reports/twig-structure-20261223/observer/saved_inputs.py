from pathlib import Path
import numpy as np
src=Path('../../twig-ablation-20261219/data')
for n in ('summer','winter','rosario','garden','park'):
 a=np.load(src/f'records/{n}.npz')
 d={k:a[k] for k in a.files if k in ('T','K','gt','lever','rates','stamps','acc','keys','cuts','obs') or k.startswith('main_')}
 d['live']=np.load(src/f'frozen/{n}-main-observer.npz')['p']
 np.savez_compressed('data/'+n+'.npz',**d)
