import os
from pathlib import Path
import cv2,numpy as np
from zipfile import ZipFile
from concurrent.futures import ProcessPoolExecutor
from geometry import geometry
cv2.setNumThreads(1)
base=Path(os.environ['PRE'])
frames=Path(os.environ['FRAMES'])
def tracks(a,b,xy,w):
    p=xy.astype('float32').reshape(-1,1,2).copy()
    opts=dict(winSize=(w,w),maxLevel=3,flags=cv2.OPTFLOW_USE_INITIAL_FLOW,criteria=(3,30,.01))
    v,s,err=cv2.calcOpticalFlowPyrLK(a,b,p,p.copy(),**opts)
    x,t,_=cv2.calcOpticalFlowPyrLK(b,a,v,p.copy(),**opts)
    fb=np.linalg.norm(x[:,0]-p[:,0],axis=1)
    h,width=b.shape
    valid=s[:,0].astype(bool)&t[:,0].astype(bool)&(v[:,0]>=13).all(1)&(v[:,0]<[width-13,h-13]).all(1)&(fb<.5)
    return v[:,0],valid,fb,err[:,0]

def measure(a,b,x):
    fit=[]
    for w in [9,17,25]:
        v,s,fb,err=tracks(a,b,x,w)
        fit.append(np.column_stack([v,s,fb,err]))
    # Contrast and corner strength of the source patch only.
    ix,iy=np.round(x).astype(int).T
    e=cv2.cornerEigenValsAndVecs(a,17,3)[iy,ix,:2]
    return np.column_stack([*fit,e])
def forest(n):
    os.chdir(base)
    J,y,v,normal=geometry(n)
    z=np.load('measurements/'+n+'-stencil.npz')
    r=np.load('inputs/'+n+'-obs.npz')
    rows=np.split(r['rows'],r['cut'][:-1])
    rows=np.vstack([rows[k//2]for k in z['keys']])
    raw=np.load('inputs/'+n+'-pixels.npz')['a']
    ix=np.flatnonzero(rows[:,1]==rows[:,0]+1)[(raw[:,11]>0)&(raw[:,12]>0)&(raw[:,6]<.5)]
    np.testing.assert_allclose(rows[ix,2:6],v[:,1:5],atol=.01,rtol=0.)
    branch='twig' if n=='m3ed' else 'klt'
    mask=np.load('fits/'+n+'-'+branch+'-mask.npy')[ix]
    F=[]
    def image(k):return cv2.imread(str(frames/n/f'{int(k):05d}-0.png'),0)
    prev=-10
    for ids in np.split(np.arange(len(v)),np.flatnonzero(np.diff(v[:,0]))+1):
        k=v[ids[0],0]
        a=b if prev+1==k else image(k)
        b=image(k+1);prev=k
        F.append(measure(a,b,v[ids,1:3]))
    F=np.vstack(F)
    np.testing.assert_allclose(F[:,5:7],v[:,3:5],atol=.011,rtol=0.)
    print(n,len(v),mask.sum(),F[:,7].mean(),flush=True)
    np.savez_compressed(out/'inputs'/n,frame=v[:,0].astype(int),xy=v[:,1:3].astype(int),F=F.astype('float32'),signed=y,normal=normal,J=J,mask=mask)
def grove():
    z=np.genfromtxt('inputs/grove.csv',names=True,dtype=None,encoding='utf8',delimiter=',')
    with ZipFile(base.parent/'twig-residuals-20261222/external/other-gt-flow.zip')as f:
        for n in ['Grove2','Grove3']:
            v=z[z['scene']==n]
            x=np.column_stack([v['x'],v['y']]).astype(int)
            a,b=[cv2.imread('inputs/'+n+str(i)+'.png',0)for i in [0,1]]
            raw=f.read(next(k for k in f.namelist()if '/'+n+'/' in k and k.endswith('.flo')))
            flow=np.frombuffer(raw,'<f4',offset=12).reshape(*a.shape,2)
            gt=x+flow[x[:,1],x[:,0]]
            np.testing.assert_allclose(gt,np.column_stack([v['gx'],v['gy']]),atol=.0001)
            F=measure(a,b,x)
            np.testing.assert_array_equal(F[:,7],v['accepted'])
            np.savez_compressed('inputs/'+n,F=F,xy=x,gt=gt,flow=flow)
out=Path.cwd()
if __name__=='__main__':
    grove()
    with ProcessPoolExecutor(2) as p:list(p.map(forest,['m3ed','ponds','sand']))
