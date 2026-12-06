"""Past-image sparse stereo measurements, independent of BA poses and depth."""
import csv,json,time
from collections import OrderedDict
from pathlib import Path
import cv2
import numpy as np
from stereo_matcher import match_sparse

VARIANTS=('native','common_sgbm','common_sparse','sparse_fill')


def measure(left,right,pixels,fb,zmax,*,bias=1.5,sigma=.5):
 pixels=np.asarray(pixels,dtype=np.int64).reshape(-1,2)
 d=match_sparse(left,right,pixels);back=np.full(len(d),np.nan);cycle=np.full(len(d),np.nan)
 ids=np.flatnonzero(np.isfinite(d));W=left.shape[1]
 if len(ids):
  rp=pixels[ids].copy();rp[:,0]=np.rint(pixels[ids,0]-d[ids]).astype(int)
  flipped=rp.copy();flipped[:,0]=W-1-rp[:,0]
  reverse=match_sparse(np.ascontiguousarray(right[:,::-1]),np.ascontiguousarray(left[:,::-1]),flipped)
  back[ids]=reverse;cycle[ids]=np.abs(rp[:,0]+reverse-pixels[ids,0])
 rho=(d+bias)/fb
 valid=np.isfinite(rho)&np.isfinite(cycle)&(cycle<=1.)&(rho>1/zmax)&(rho<1/.3)
 precision=np.where(valid,min((fb/sigma)**2,1e6),0.);rho=np.where(valid,rho,0.)
 return rho,precision,dict(disparity=d,reverse=back,cycle=cycle,valid=valid)


def choose(variant,native_rho,native_precision,rho,precision):
 assert variant in VARIANTS
 nr,np_=np.asarray(native_rho),np.asarray(native_precision);r,p=np.asarray(rho),np.asarray(precision)
 if variant=='native':return nr.copy(),np_.copy()
 common=(nr>0)&(np_>0)&(r>0)&(p>0)
 if variant=='common_sgbm':return np.where(common,nr,0),np.where(common,np_,0)
 if variant=='common_sparse':return np.where(common,r,0),np.where(common,np_,0)
 return r.copy(),p.copy()


class SparseStereo:
 def __init__(self,root,queries,fb,zmax,out,variant,*,cache_frames=32):
  assert variant in VARIANTS and cache_frames>0
  self.root=Path(root);self.queries=Path(queries);self.fb=fb;self.zmax=zmax;self.variant=variant;self.limit=cache_frames
  self.rows={}
  for cam in ('cam0','cam1'):
   with (self.root/'mav0'/cam/'data.csv').open() as f:self.rows[cam]=[(int(r[0]),r[1]) for r in csv.reader(f) if r and not r[0].startswith('#')]
  assert [r[0] for r in self.rows['cam0']]==[r[0] for r in self.rows['cam1']]
  self.frontier=-1;self.cache=OrderedDict();self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
  self.log=(self.out/'sparse-stereo-measurements.csv').open('w',buffering=65536);self.log.write('available_frame,frame,x,y,disparity,reverse,cycle,valid\n')
  self.events=(self.out/'sparse-stereo-events.jsonl').open('w',buffering=1)
  self.stats=dict(variant=variant,frames=0,stereo_image_loads=0,unique_pixel_computations=0,valid_pixel_computations=0,requests=0,common_requests=0,recovered_requests=0,total_helper_s=0.,max_cached_frames=0,GT_in_matching=False)

 def _images(self,frame):
  assert 0<=frame<=self.frontier,'Future stereo image requested'
  if frame in self.cache:self.cache.move_to_end(frame);return self.cache[frame]
  pair=[cv2.imread(str(self.root/'mav0'/cam/'data'/self.rows[cam][frame][1]),0) for cam in ('cam0','cam1')]
  assert all(p is not None for p in pair) and pair[0].shape==pair[1].shape
  row=(*pair,{})
  self.cache[frame]=row;self.stats['stereo_image_loads']+=1
  while len(self.cache)>self.limit:self.cache.popitem(last=False)
  self.stats['max_cached_frames']=max(self.stats['max_cached_frames'],len(self.cache));return row

 def advance(self,frame,left):
  start=time.perf_counter();assert frame==self.frontier+1
  self.frontier=frame;L,_,_=self._images(frame)
  if left.ndim==3:left=cv2.cvtColor(left,cv2.COLOR_RGB2GRAY)
  assert np.array_equal(left,L),'SP/CT3 and stereo source left images differ'
  self.stats['frames']+=1;self.stats['total_helper_s']+=time.perf_counter()-start

 def sample(self,frames,xy,native_rho,native_precision):
  start=time.perf_counter();frames=np.asarray(frames,int);xy=np.asarray(xy);nr=np.asarray(native_rho);np_=np.asarray(native_precision)
  assert len(frames)==len(xy)==len(nr)==len(np_)
  r=np.zeros(len(frames));p=np.zeros_like(r)
  if self.variant=='native':return nr.copy(),np_.copy(),(nr>0)&(np_>0)
  finite=np.isfinite(xy).all(1);pixels=np.rint(np.where(finite[:,None],xy,0)).astype(int)
  for frame in np.unique(frames):
   L,R,cache=self._images(int(frame));H,W=L.shape
   ids=np.flatnonzero((frames==frame)&finite&(xy[:,0]>=0)&(xy[:,0]<W)&(xy[:,1]>=0)&(xy[:,1]<H)&(pixels[:,0]>=0)&(pixels[:,0]<W)&(pixels[:,1]>=0)&(pixels[:,1]<H))
   keys=[tuple(v) for v in pixels[ids]];missing=list(dict.fromkeys(k for k in keys if k not in cache))
   if missing:
    rho,weight,audit=measure(L,R,np.array(missing),self.fb,self.zmax)
    for j,key in enumerate(missing):
     cache[key]=(rho[j],weight[j]);self.log.write(f'{self.frontier},{frame},{key[0]},{key[1]},{audit["disparity"][j]:.9g},{audit["reverse"][j]:.9g},{audit["cycle"][j]:.9g},{int(audit["valid"][j])}\n')
    self.stats['unique_pixel_computations']+=len(missing);self.stats['valid_pixel_computations']+=int((weight>0).sum())
   for i,key in zip(ids,keys):r[i],p[i]=cache[key]
  self.stats['requests']+=len(frames);self.stats['common_requests']+=int(((nr>0)&(np_>0)&(p>0)).sum());self.stats['recovered_requests']+=int(((np_<=0)&(p>0)).sum())
  out,weight=choose(self.variant,nr,np_,r,p);self.stats['total_helper_s']+=time.perf_counter()-start
  return out,weight,(out>0)&(weight>0)

 def birth(self,frame,rho,precision):
  if self.variant=='native':return rho,precision
  with np.load(self.queries/f'frame_{frame:06d}.npz') as q:xy=q['xy'];valid=q['valid'].astype(bool)
  ids=np.flatnonzero(valid);pix=np.rint(xy[ids]).astype(int);H,W=rho.shape
  good=((pix>=0)&(pix<[W,H])).all(1);ids=ids[good];pix=pix[good];x,y=pix.T
  nr,np_=rho[y,x],precision[y,x]
  a,b,_=self.sample(np.full(len(ids),frame),xy[ids],nr,np_)
  rr,pp=rho.copy(),precision.copy();rr[y,x]=a;pp[y,x]=b
  self.events.write(json.dumps(dict(frame=frame,native_birth=int((np_>0).sum()),output_birth=int((b>0).sum()),max_camera_frame_used=self.frontier))+'\n')
  return rr,pp

 def close(self):
  self.log.close();self.events.close();(self.out/'sparse-stereo-summary.json').write_text(json.dumps(self.stats,indent=2))
