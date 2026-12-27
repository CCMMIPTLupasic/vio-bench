"""Rebuild upstream poses in an adjacent TWIG probability replay directory."""
from build import *
import sys
base=Path.cwd()
sys.path.insert(0,str(OLD.absolute()))
os.chdir(OLD)
from trajectory import poses
from robust_turn import RobustTurn
from prior import value
for n in ROUTES:
    ref=dict(np.load('inputs/'+n+'-ref.npz'))
    v=np.load('result/'+n+'-compare.npz')
    x,_=poses(ref,v['base'],RobustTurn(rate_correction=value()))
    np.save(base/'inputs'/(n+'-base.npy'),x)
    np.savez_compressed(base/'inputs'/(n+'-imu.npz'),acc=ref['acc'],stamps=ref['stamps'])
