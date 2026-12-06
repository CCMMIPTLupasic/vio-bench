"""Registered CPU input audit; noGT or GPU imports and no data modification."""
import hashlib,json,os,sys,tarfile,time,traceback
from pathlib import Path
import numpy as np
from clearml import Task
H=Path(__file__).resolve().parent;p=json.loads((H/'plan.json').read_text());c=next(c for c in p['cases'] if c['key']=='m3ed')
sys.path[:0]=[str(H),str(Path(p['code_root'])/'methods/leapvo'),p['code_root']]
from online_depth import OnlineDepthSequence
from geometry_provider import transform
out=H/'input-audit';out.mkdir(exist_ok=False)
task=Task.init(project_name='vio-bench',task_name='depth-mechanism/m3ed/input-audit/20261205',task_type=Task.TaskTypes.data_processing,reuse_last_task_id=False,auto_connect_frameworks=False,auto_resource_monitoring=False,auto_connect_streams=False)
task.connect(dict(case=c,source='12uniformframes across fullindex, immutable rawopticalZ+SPqueries; noGT',variants=['native','range_only','geometry_first'],checks='Originalprovider equality,commonrho+precision equality,restored/lostpoints,calibratedrange,sourcehashes',limits='CPU1,120s,noGPU/NN'))
try:
 start=time.perf_counter();reader=OnlineDepthSequence(c['prepared'],z_max=c['zmax'],max_dt_ms=0,noise_model='disparity',sigma_disp_px=.5)
 rows=[];packets={}
 for f in np.linspace(0,len(reader.rows)-1,12).astype(int):
  stamp,image=reader.rows[f];native=reader.load(stamp,image);rec=reader.frames[stamp]
  assert rec['path'] is not None
  with np.load(reader.root/rec['path'],allow_pickle=False) as z:depth=z['depth_m']
  original=depth.copy();computed={name:transform(depth,reader.noise,reader.max_precision,name) for name in ('native','range_only','geometry_first')}
  np.testing.assert_array_equal(native[0],computed['native'][0]);np.testing.assert_array_equal(native[1],computed['native'][1]);np.testing.assert_array_equal(depth,original)
  query=Path(c['raw_cache'])/'query_points'/f'frame_{f:06d}.npz'
  with np.load(query,allow_pickle=False) as z:xy=z['xy'][z['valid']]
  x,y=np.rint(xy).astype(int).T;x=np.clip(x,0,reader.shape[1]-1);y=np.clip(y,0,reader.shape[0]-1)
  row=dict(frame=int(f),points=len(xy),query_SHA256=hashlib.sha256(query.read_bytes()).hexdigest(),rawdepth_SHA256=rec['sha256'],variants={})
  base=native[1]>0
  for name,(rho,weight) in computed.items():
   mask=weight>0;common=base&mask
   np.testing.assert_array_equal(rho[common],native[0][common]);np.testing.assert_array_equal(weight[common],native[1][common])
   assert np.isfinite(rho).all() and np.isfinite(weight).all();assert (rho[mask]>1/reader.noise['z_max']).all()
   row['variants'][name]=dict(accepted=int(mask[y,x].sum()),restored=int((mask&~base)[y,x].sum()),lost=int((base&~mask)[y,x].sum()),whole_image_accepted=int(mask.sum()),max_Z_m=float(np.max(1/rho[mask])) if mask.any() else None)
   packets[f'f{f}_{name}_rho']=rho[y,x];packets[f'f{f}_{name}_weight']=weight[y,x]
  rows.append(row)
 result=dict(status='done',task_id=task.id,CPU_wall_s=time.perf_counter()-start,frames=len(rows),points=sum(r['points'] for r in rows),variants={name:{k:sum(r['variants'][name][k] for r in rows) for k in ('accepted','restored','lost')} for name in computed},original_provider_exact=True,common_measurements_exact=True,input_unmodified=True,scope='Selected12frames; fullAPE and whole-routecoverage are separate GPU results.')
 (out/'frames.json').write_text(json.dumps(rows,indent=2));np.savez_compressed(out/'sampled-priors.npz',**packets);(out/'result.json').write_text(json.dumps(result,indent=2));(H/'input-audit.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True)
except BaseException:(out/'error.txt').write_text(traceback.format_exc());raise
finally:
 bundle=out/'audit-bundle.tar.gz'
 with tarfile.open(bundle,'w:gz') as tar:
  for f in list(out.glob('*.json'))+list(out.glob('*.npz'))+[Path(__file__),H/'geometry_provider.py',H/'CPU-contracts.txt']:
   if f.exists():tar.add(f,arcname=f.name)
 task.upload_artifact('audit-bundle',artifact_object=str(bundle),wait_on_upload=True)
 if (out/'result.json').exists():task.mark_completed()
 else:task.mark_failed(status_reason='see CPU auditerror')
 task.close()
if (out/'result.json').exists():(H/'INPUT_AUDIT_OK.json').write_text(json.dumps(result,indent=2))
