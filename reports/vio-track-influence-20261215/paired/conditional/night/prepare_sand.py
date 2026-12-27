from pathlib import Path
import numpy as np,json,hashlib,yaml,shutil,time
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def prepare(ds,dst):
 r=dst.parent/'m3ed-sand'
 assert (r/'ready').is_file()
 work=r/'images'
 for fname in ('sand.npz','sand-input.json'):shutil.copyfile(r/fname,dst/fname)
 cal=yaml.safe_load((work/'intrinsics.yaml').read_text())
 fb=cal['baseline_m']*cal['fx']
 source=dict(asl=str(work),fb=fb,sgbm=dict(ndisp=128,blockSize=5,P1=200,P2=800,uniquenessRatio=10,speckleWindowSize=100,speckleRange=2,min_valid_disparity=.5))
 imu=work/'mav0/imu0/data.csv'
 cfg=dict(schema='vio-bench.imu-sidecar.v1',imu_csv=str(imu),imu_sha256=sha(imu),T_imu_cam=cal['T_imu_rect'],gyro_mode='estimate',time_offset_s=0,gyro_density=.005,gyro_bias_sigma=.003,gyro_bias_rad_s=[0.,0.,0.],noise={'gyro_bias_walk':.0003},rotation_floor_rad=.003,max_gap_s=.03)
 (work/'gyro.json').write_text(json.dumps(cfg))
 frames=[]
 for line in (work/'mav0/cam0/data.csv').read_text().splitlines():
  t,name=line.split(',')
  frames.append(dict(image_timestamp_ns=int(t),image=name,image_sha256=sha(work/'mav0/cam0/data'/name),path=None,source_right_sha256=sha(work/'mav0/cam1/data'/name)))
 manifest=dict(schema='vio-bench.rgbd.v1',quantity='optical_z',units='m',registered_to='cam0',depth_time_offset_ns=0,frames=frames,calibration_and_index={p:sha(work/p) for p in ('intrinsics.yaml','mav0/cam0/data.csv')},source=source)
 (work/'depth-manifest.json').write_text(json.dumps(manifest))
 assert len(frames)==int((r/'ready').read_text())
 return work,len(frames)
