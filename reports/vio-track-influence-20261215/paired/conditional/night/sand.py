from ranges import Remote,source,ThreadPoolExecutor
from stereo_rect import maps,rect_geometry
import h5py,time,shutil,requests,cv2,json,hashlib,yaml,io
import numpy as np
from pathlib import Path
from scipy.spatial.transform import Rotation
cv2.setNumThreads(1)
root=Path.cwd()
work=root/'images'
ds='car_forest_sand_1'
def calib(g):
 c=g['calib']
 return dict(model=c['camera_model'][()].decode(),distortion_model=c['distortion_model'][()].decode(),intrinsics=c['intrinsics'][()].tolist(),distortion=c['distortion_coeffs'][()].tolist(),resolution=c['resolution'][()].tolist(),T_P_cam=c['T_to_prophesee_left'][()].tolist())
def write(p,v):p.write_text(json.dumps(v,allow_nan=False))
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def stage():
 r=Remote(source(ds)+'_data.h5')
 with h5py.File(r,'r') as f:
  o=f['ovc']
  a0,a1=calib(o['left']),calib(o['right'])
  T=np.array(o['imu/calib/T_to_prophesee_left'])
  c=dict(cam0=a0,cam1=a1,T_imu_cam0=np.linalg.inv(T)@a0['T_P_cam'],T_imu_cam1=np.linalg.inv(T)@a1['T_P_cam'])
  geom=rect_geometry(c)
  size=geom['width'],geom['height']
  K=np.array([[geom['fx'],0,geom['cx']],[0,geom['fy'],geom['cy']],[0,0,1.]])
  info={k:v for k,v in geom.items() if k not in ('R0','R1','T_imu_rect','baseline')}
  info.update(T_imu_rect=geom['T_imu_rect'].tolist(),camera_model='pinhole',baseline_m=geom['baseline'])
  work.mkdir(exist_ok=True)
  (work/'intrinsics.yaml').write_text(yaml.safe_dump(info))
  stamps=np.array(o['ts']).astype(np.int64)
  ts=np.array(o['imu/ts']).astype(np.int64)
  acc=np.array(o['imu/accel']);gyr=np.array(o['imu/omega'])
  ok=(ts>=stamps[0]-1000000)&(ts<=stamps[-1]+1000000)&np.isfinite(acc).all(1)&np.isfinite(gyr).all(1)
  t,ix=np.unique(ts[ok],return_index=True)
  imu=work/'mav0/imu0/data.csv';imu.parent.mkdir(parents=True,exist_ok=True)
  np.savetxt(imu,np.c_[t*1000,gyr[ok][ix],acc[ok][ix]],fmt=['%.0f']+['%.15g']*6,delimiter=',')
  print('input',info,'clock',stamps[[0,-1]],t[[0,-1]],np.diff(t).max(),flush=True)
  assert np.diff(t).max()<30000
  selected=np.arange(0,len(stamps),3)
  times=stamps[selected]*1000
  b=requests.get(source(ds)+'_pose_gt.h5',timeout=50)
  b.raise_for_status()
  with h5py.File(io.BytesIO(b.content),'r') as z:
   gtpose=np.linalg.inv(z['Cn_T_C0'][:])@T
   gt=np.c_[z['ts'][:]*1.e-6,gtpose[:,:3,3],Rotation.from_matrix(gtpose[:,:3,:3]).as_quat()]
   assert (np.diff(gt[:,0])>0).all()
  np.savez_compressed(root/'sand.npz',gt=gt,lever=np.zeros(3),times_ns=times,T=geom['T_imu_rect'],K=K,stamps=t*1.e-6,rates=gyr[ok][ix],acc=acc[ok][ix])
  report=dict(url=source(ds)+'_data.h5',gt_sha256=hashlib.sha256(b.content).hexdigest(),etag=r.etag,input_size=r.size,n=len(times),T_P_imu=T.tolist(),left=a0,right=a1,calibration=info,imu_sha256=sha(imu),cam_hashes=[])
  write(root/'sand-input.json',report)
  for j,side in enumerate(('left','right')):
   img=work/f'mav0/cam{j}/data'
   img.mkdir(parents=True,exist_ok=True)
   rect=maps((a0,a1)[j],geom['R'+str(j)],K,size)
   h=o[side+'/data']
   assert h.chunks==(1,800,1280,1)
   hh=hashlib.sha256()
   r.pending={}
   with ThreadPoolExecutor(max_workers=4) as pool:
    def future(i):
     file=img/(str(times[i])+'.png')
     if file.exists() and cv2.imread(str(file),0) is not None:return
     chunk=h.id.get_chunk_info_by_coord((int(selected[i]),0,0,0))
     key=(chunk.byte_offset,chunk.size)
     r.pending[key]=pool.submit(r.read_at,*key)
    for i in range(10):future(i)
    for i,k in enumerate(selected):
     if i%50==0:
      print(side,i,len(selected),len(r.pending),r.bytes//2**20,time.time(),flush=True)
      assert len(r.pending)<=15 and r.bytes<3700*2**20 and shutil.disk_usage(work).free>1800*2**20
     file=img/(str(times[i])+'.png')
     if not file.exists() or cv2.imread(str(file),0) is None:
      x=cv2.remap(h[int(k),:,:,0],*rect,cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT)
      assert x.shape==(400,640)
      assert cv2.imwrite(str(file),x)
     if i+10<len(selected):future(i+10)
     hh.update(file.read_bytes())
   report['cam_hashes'].append(hh.hexdigest())
   (img.parent/'data.csv').write_text(''.join(f'{stamp},{stamp}.png\n' for stamp in times))
  report['range_bytes']=r.bytes
  write(root/'sand-input.json',report)
  (root/'ready').write_text(str(len(times)))
  print('READY',len(times),r.bytes,flush=True)
if __name__=='__main__':stage()
