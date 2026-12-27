from baseline import DS,data
import numpy as np
from pathlib import Path
import inspect
from tools.native_joint.streaming import TiltStream,_unit
from tools.native_joint.anchor_stream import Anchor
from tools.native_joint.horizon_scale import HorizonScale
Path("cache").mkdir(exist_ok=True)
Path("published.py").write_text('''"""Standalone snapshot of the online estimator for numerical checks."""
from collections import deque
import numpy as np
from scipy.spatial.transform import Rotation

'''+ '\n\n'.join(inspect.getsource(k) for k in [_unit,TiltStream,Anchor,HorizonScale]))
for n in DS:
    a=data(n)
    raw=np.load(n+'.npz')['raw']
    np.savez_compressed('cache/'+n+'.npz',raw=raw,**{k:a[k] for k in ('stamps','acc','native','head','at')})
