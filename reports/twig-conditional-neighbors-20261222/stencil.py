"""Re-track symmetric neighbors from target to source independently of the center."""
from validate_ct import *
from functools import lru_cache

OFF=np.array([[0,0],[12,0],[-12,0],[0,12],[0,-12]],np.float32)
@lru_cache(maxsize=5)
def image(n,k):
    path=Path(os.environ['FRAMES'])/n/f'{k:05d}-0.png'
    im=cv2.imread(str(path),0)
    if im is None:raise FileNotFoundError(path)
    return im

def track(a,b,p,initial=None):
    p=np.asarray(p,dtype=np.float32).reshape(-1,1,2).copy()
    guess=p.copy() if initial is None else initial.astype(np.float32).reshape(-1,1,2).copy()
    xy,ok,err=cv2.calcOpticalFlowPyrLK(a,b,p,guess,winSize=(17,17),maxLevel=3,
                     flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01))
    h,w=a.shape
    valid=ok[:,0].astype(bool)&(p[:,0]>=9).all(1)&(p[:,0]<[w-9,h-9]).all(1)
    valid&=(xy[:,0]>=9).all(1)&(xy[:,0]<[w-9,h-9]).all(1)
    return xy[:,0],valid,err[:,0]

def sample(fr,to,rows):
    xy=rows[:,4:6];uv=rows[:,2:4]
    # Match the original reverse initialization only for the center.
    points=(xy[:,None]+OFF[None]).reshape(-1,2)
    init=points.copy()
    init[::len(OFF)]=uv
    back,ok,err=track(to,fr,points,init)
    returned,checked,_=track(fr,to,back,points)
    dist=np.linalg.norm(returned-points,axis=1)
    good=(ok & checked & (dist<.5)).reshape(-1,len(OFF))
    back=back.reshape(-1,len(OFF),2)
    estimate=back-uv[:,None]-OFF[None]
    return np.column_stack([estimate.reshape(len(rows),-1),good,dist.reshape(len(rows),-1),err.reshape(len(rows),-1)[:,0]])

def generate(n,a):
    clock=np.load(Path(os.environ['FRAMES'])/n/'imu.npz')['clock']
    np.testing.assert_allclose(clock[:len(a['native'])],a['native'][:,0],atol=1.e-6,rtol=0.)
    lengths=[];out=[];keys=[]
    for k,rows in a['obs'].items():
        if k+2>=len(a['native']) or a['native'][k+2,0]>a['at'][-1]:continue
        one=np.zeros((len(rows),21),dtype=np.float32)
        for i,j in [(0,1),(1,0),(1,2),(2,1)]:
            use=(rows[:,0]==i)&(rows[:,1]==j)
            if np.any(use):one[use]=sample(image(n,k+i),image(n,k+j),rows[use])
        keys.append(k);lengths.append(len(rows));out.append(one)
        if k%200==0:print(n,k,flush=True)
    data=np.vstack(out)
    print(n,len(data),np.percentile(np.linalg.norm(data[:,:2],axis=1),[50,95,99,100]),flush=True)
    np.savez_compressed('measurements/'+n+'-stencil',keys=keys,cuts=np.cumsum([0]+lengths),data=data)
if __name__=='__main__':
    generate('m3ed',load('m3ed'))


def reverse_support(source,target,rows,pixel=.7):
    """Use at the KLT stage before selecting anchors. Returns per-row weights and diagnostics."""
    from neighbors import dense,multiplier
    if not len(rows):return np.empty(0),np.empty((0,4))
    points=(rows[:,None,4:6]+OFF[None,1:]).reshape(-1,2)
    back,ok,_=track(target,source,points)
    again,valid,_=track(source,target,back,points)
    status=ok&valid&(np.linalg.norm(again-points,axis=1)<.5)
    z=np.zeros((len(rows),15),dtype=np.float64)
    z[:,2:10]=(back.reshape(-1,4,2)-rows[:,None,2:4]-OFF[None,1:]).reshape(-1,8)
    z[:,11:15]=status.reshape(-1,4)
    h=dense(z)
    return multiplier(h[:,1],pixel),h
