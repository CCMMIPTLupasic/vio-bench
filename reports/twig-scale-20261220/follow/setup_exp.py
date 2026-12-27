from pathlib import Path
import sys
out=Path(__file__).resolve().parent
sys.path.insert(0,str(out.parent))
from contrast import *
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R, Slerp
from tools.native_joint import joint_packet as j
m=here.parent/'vio-native-joint-20261211-131557/snapshot-final/input-reference/m3ed-original-cache'
s=here.parent/'vio-joint-development-20261211/diagnostic/summer'
def interpolate(a,t):
    g=a['gt']
    return np.column_stack([t,*[np.interp(t,g[:,0],p) for p in g[:,1:4].T],Slerp(g[:,0],R.from_quat(g[:,4:8]))(t).as_quat()])
def packet(f,root):
    with np.load(root/'track_cache'/('frame_%06d.npz'%f)) as z:
        uv=z['tracks'][0].astype(float)
        valid=(z['visibility'][0]>.5)&np.all((uv>=13)&(uv<[627,387]),axis=-1)
        return uv,valid
def adjacent(uv,valid,i,jj):
    ok=valid[i]&valid[jj]
    return uv[i,ok],uv[jj,ok]
