from pathlib import Path
import zipfile,hashlib,json,csv,io,os
root=Path(__file__).parent
gpu=root.parent/'gpu'
z=zipfile.ZipFile(gpu/'run.zip')
files=[n for n in z.namelist() if n.startswith('tools/') and n.endswith('.py')]
for batch,folders in [('pace.zip',['']),('extras.zip',[k+'/' for k in ('city','sand','ponds','grass1','grass2','rough')])]:
    with zipfile.ZipFile(gpu/batch) as other:
        for folder in folders:
            assert all(other.read(folder+n)==z.read(n) for n in files)
for f in files:
    b=z.read(f);path=root/f
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_bytes()==b
    else:path.write_bytes(b)
assert all((root/'tools/native_joint'/p).exists() for p in ['velocity_window.py','gravity_window.py','tilt_observer.py'])
allfiles=[]
with zipfile.ZipFile(gpu/'runs.zip') as ar:
 for name in ar.namelist():
    if not name.endswith('/result.json'): continue
    a=json.loads(ar.read(name))
    if a['record']['variant'] not in ['singleobserver','singleobserver-pace']:continue
    q=a['profile']['parameters']
    if allfiles:assert q==params
    params=q
    summary=a['summary']
    keys=['model','student_df','confidence_used','corrected_queries_fed_to_tracker','nominal_sigma_floor_px','gyro_active','dispersion_is_calibrated']
    cfg={k:summary[k] for k in keys}
    if allfiles:assert cfg==measurement
    measurement=cfg
    allfiles.append(name)
assert len(allfiles)==18,len(allfiles)
sha=lambda b:hashlib.sha256(b).hexdigest()
manifest={n:sha(z.read(n)) for n in sorted(files)}
digest=sha(json.dumps(manifest,sort_keys=True).encode())
lock=dict(profile='balanced-observer',date='2026-12-17',source_sha256=digest,parameters=params,anchor_lag=14,measurement=measurement,files=manifest)
Path('observer.lock.json').write_text(json.dumps(lock,indent=2,ensure_ascii=False)+'\n')
print(digest,len(files),len(allfiles))
