"""One private, temporary RGB-D replay folder per M3DGR route. Never write into source."""
from pathlib import Path
import cv2,hashlib,yaml,json,numpy as np,shutil,time
from rosbags.rosbag1 import Reader
from rosbags.typesys import Stores,get_typestore
from compressed import depth_png,compressed_gray
ROOT=Path('/srv/mlteam/workspace/VIO-Benchmark/datasets/sequences')
CASES={'grass1':'Grass01','grass2':'Grass02','rough':'Z-Rough-Road01'}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):p.write_text(json.dumps(v,allow_nan=False))
def prepare(ds,work,dst,limit=None):
 cv2.setNumThreads(1)
 name=CASES[ds]
 src=ROOT/'prepared'/name
 manifest=json.loads((src/'manifest.json').read_text())
 assert manifest['source_bag']['official_sha256_verified']
 assert sha(src/'calibration.yaml')==manifest['calibration_sha256']
 c=yaml.safe_load((src/'calibration.yaml').read_text())
 cam=c['camera'];W,H=cam['width'],cam['height']
 assert not any(cam['distortion']) and cam['model']=='pinhole' and (W,H)==(640,480)
 imu=src/'mav0/imu0/data.csv'
 it=np.loadtxt(imu,delimiter=',')[:,0]
 assert np.all(np.diff(it)>0) and np.diff(it).max()<30_000_000
 images=[(int(t),path) for t,path in (line.strip().split(',') for line in (src/'mav0/cam0/data.csv').read_text().splitlines() if not line.startswith('#'))]
 img=dict(images[2::3][:limit]);times=list(img)
 assert min(img)>it[0] and max(img)<it[-1] and np.diff(times).min()>0
 print(ds,'preparing',len(img),flush=True)
 for sub in ('mav0/cam0/data','mav0/depth0/data','mav0/imu0'):(work/sub).mkdir(parents=True,exist_ok=False)
 shutil.copyfile(imu,work/'mav0/imu0/data.csv')
 fx,fy,cx,cy=cam['intrinsics']
 K=dict(width=W,height=H,fx=fx,fy=fy,cx=cx,cy=cy,T_imu_rect=c['T_imu_camera'],camera_model='pinhole')
 (work/'intrinsics.yaml').write_text(yaml.safe_dump(K))
 (work/'mav0/cam0/data.csv').write_text(''.join(f'{t},{img[t]}\n' for t in times))
 cal=dict(schema='vio-bench.imu-sidecar.v1',imu_csv=str(work/'mav0/imu0/data.csv'),imu_sha256=sha(imu),T_imu_cam=c['T_imu_camera'],gyro_mode='estimate',time_offset_s=0,gyro_density=.005,gyro_bias_sigma=.003,gyro_bias_rad_s=[0.,0.,0.],noise={'gyro_bias_walk':.0003},rotation_floor_rad=.003,max_gap_s=.03)
 save(work/'gyro.json',cal)
 store=get_typestore(Stores.ROS1_NOETIC)
 depths={};seen=set();quality=[]
 with Reader(ROOT/'raw_ros1'/(name+'.bag')) as reader:
  cc=[c for c in reader.connections if c.topic in ('/camera/aligned_depth_to_color/image_raw/compressedDepth',cam['topic'])]
  assert len(cc)==2
  for conn,_,raw in reader.messages(connections=cc):
   m=store.deserialize_ros1(raw,conn.msgtype)
   t=int(m.header.stamp.sec)*10**9+int(m.header.stamp.nanosec)
   if t not in img:continue
   assert m.header.frame_id==cam['frame_id']
   file=work/'mav0/cam0/data'/img[t]
   if conn.topic==cam['topic']:
    assert t not in seen and (src/'mav0/cam0/data'/img[t]).read_bytes()==m.data.tobytes()
    if len(seen)<3:assert compressed_gray(m).shape==(H,W)
    file.write_bytes(m.data.tobytes());seen.add(t)
   else:
    assert t not in depths
    z=depth_png(m)
    assert z.shape==(H,W)
    dep=work/'mav0/depth0/data'/(str(t)+'.npz')
    # direct raw 16UC1, REP-118 mm definition
    x=(z.astype(float)*.001).astype(np.float32);x[z==0]=np.nan
    np.savez_compressed(dep,depth_m=x)
    depths[t]=dict(image_timestamp_ns=t,image=img[t],depth_timestamp_ns=t,source_depth_timestamp_ns=t,path=str(dep.relative_to(work)),sha256=sha(dep))
    quality.append(float(((x>=.3)&(x<=10)).mean()))
    if len(depths)%250==0:
     assert shutil.disk_usage(work).free>1500*2**20
     print(ds,len(depths),'frames',flush=True)
   if min(len(seen),len(depths))==len(img):break
 assert seen==set(depths)==set(img),(len(img),len(seen),len(depths),len(seen-set(depths)))
 for t in times:depths[t]['image_sha256']=sha(work/'mav0/cam0/data'/img[t])
 save(work/'depth-manifest.json',dict(schema='vio-bench.rgbd.v1',quantity='optical_z',units='m',registered_to='cam0',depth_time_offset_ns=0,frames=[depths[t] for t in times],calibration_and_index={p:sha(work/p) for p in ('intrinsics.yaml','mav0/cam0/data.csv')}))
 # Separate scoring folder. GT never enters the RGB-D input directory.
 gt=np.loadtxt(src/'evaluation/groundtruth.tum')
 assert (np.diff(gt[:,0])>0).all()
 np.savez_compressed(dst/(ds+'.npz'),gt=gt,lever=np.zeros(3),times_ns=times,valid=quality)
 info=dict(name=name,n=len(times),start=times[0],end=times[-1],depth_coverage=float(np.mean(quality)),gt=len(gt),calibration=K,config=cal,source=manifest['source_bag'],gt_source=manifest['source_gt'],index=sha(work/'depth-manifest.json'),dt_max_ms=float(np.diff(times).max()/1.e6))
 save(dst/(ds+'-input.json'),info)
 print('verified',ds,len(times),'valid depth',info['depth_coverage'],flush=True)
 return len(times)
