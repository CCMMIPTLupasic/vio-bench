import os,re,sys,zipfile,hashlib,tempfile,shutil,io,subprocess
from pathlib import Path
def visible(path):
    return not path.name.startswith('.')
def sha(data):
    return hashlib.sha256(data).hexdigest()
dest=Path("twig-calibration-sources.zip")
root=Path('../../../../../vio-track-influence/tools/track_influence')
scripts=['recheck','analyze_run','consolidated','check_depth','depth_compare','external_bias','compare_offsets','rgbd_eval','rgb_validate','drift_eval','field_check','tilt','metric_offset','bias_tracks','report','preview','contribution','test_metric','test_bias','bias_joint','teso_probe','package_teso','observe','rgbd_flow','extract']
files={p:Path(p) for p in (['references.md','README.md','final.zip','motion_runs.csv','external.zip','observed.zip','tree-comparison.pdf','twig-contribution.pdf','twig-calibration.pdf','failures.json']+
    [s+'.py' for s in scripts]+[f'c{k}.zip' for k in range(1,35)]+[f'depth{n}.zip' for n in ('Tree','Ponds','Sand','City','Tracks')])}
for pat in ['gyro-*.npz','lidar?.zip','rgbA.zip','probe*.zip','stage_city.zip']:
    for p in Path('.').glob(pat):files[p.name]=p
for p in ['stage_sand.zip','stage_ponds.zip']:files[p]=Path('../night')/p
for p in ['depth_calibration.py','test_depth_calibration.py','DEPTH_CALIBRATION.md','__init__.py']:
    files['module/'+p]=root/p
for n in 'validated lidar_stats depth_comparison depth_uncertainty offset_recovery rgb_recovery response rgbd_validation rgbd_pairs tilt field lateral'.split():
    files[n+'.csv']=Path(n+'.csv')
for name in '01-ape 02-city 03-depth 04-model 05-loss 06-rgbd 07-controls 08-teso 09-rgb-ape 10-projection 11-z-shift 12-tree 13-response 14-limit 15-protocol 16-support 17-tilt 18-field 19-sources claim-1 claim-2 claim-3'.split():
    files[name+'.svg']=Path(name+'.svg')
def check(p,b):
    if p.endswith('.zip'):
        with zipfile.ZipFile(io.BytesIO(b)) as z:
            for n in z.namelist():
                assert not Path(n).is_absolute() and '..' not in Path(n).parts
                if not n.endswith(('.npz','.npy')):check(p+'/'+n,z.read(n))
    if p.endswith(('.npz','.npy','.zip','.pdf')):return
    if re.search(rb'-----BEGIN (?:OPENSSH |RSA )?PRIVATE KEY|(?:NETBIRD_TOKEN|CLEARML_API_SECRET_KEY|CLEARML_API_ACCESS_KEY|AWS_SECRET_ACCESS_KEY)\s*=\s*[A-Za-z0-9._-]{8}|Bearer [A-Za-z0-9._-]{15,}|gh[pousr]_[A-Za-z0-9]{32,}',b):
        raise ValueError(p)
lines=[]
with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
    for name,p in sorted(files.items()):
        data=p.read_bytes()
        check(name,data)
        lines.append(sha(data)+'  '+name+'\n')
        z.writestr(name,data,compress_type=zipfile.ZIP_STORED if name.endswith('.zip') else zipfile.ZIP_DEFLATED)
    z.writestr('FILES.sha256',''.join(lines))
print('files',len(files),'archive',dest.stat().st_size)
with tempfile.TemporaryDirectory(prefix='twig-audit-') as name:
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        z.extractall(name)
    with open('verification.log','w') as stream:
        for args in [['-m','pytest','-q','module','test_metric.py','test_bias.py'],['recheck.py']]:
            subprocess.run([sys.executable,*args],cwd=name,stdout=stream,stderr=subprocess.STDOUT,check=True)
    for n in 'validated lidar_stats depth_comparison depth_uncertainty offset_recovery rgb_recovery response rgbd_validation rgbd_pairs tilt field lateral'.split():
        q=Path(n+'.csv')
        assert q.read_bytes()==(Path(name)/q).read_bytes(),q
print('reproduced 12 CSV outputs')
