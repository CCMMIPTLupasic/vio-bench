"""Pack only KLT observations up to age 9; inputs were created by extract.py."""
from local import names
import numpy as np
from pathlib import Path
import os
for split,root in [('first',Path(os.environ['L'])),('second',Path(os.environ['L'])/'validate')]:
    for n in names:
        a=dict(np.load(root/'inputs'/(n+'.npz')))
        obs=a['obs']
        a['obs']=obs[obs[:,1]-a['points'][obs[:,0].astype(int),0]<=9]
        np.savez_compressed(split+'/inputs/'+n,**a)
