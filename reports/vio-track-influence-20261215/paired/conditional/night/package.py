"""Reproducible CPU report. Keep native logs, avoid image data and any credentials."""
from pathlib import Path
import hashlib,zipfile,io,json,re
d=Path(__file__).absolute().parent
root=d.parents[4]
target=d/'twig-spatial-sources.zip'
reports=['results.csv','overview.csv','comparisons.csv','crossed.csv','camera.csv','transfer.csv','logscore.csv','detrend.csv','direction.csv','direction_control.csv','offsets.csv','replay.csv','triangulate.csv','neighbors.csv','sand-neighbors.csv','ponds-neighbors.csv','likelihood.csv','local.csv','local_diff.csv','local_ds.csv','forecast.csv','ray-forecast.csv','ray_stats.csv','vertical.csv','diagnosis.csv','axis.csv','m3ed-consistency.csv','sand-consistency.csv','ponds-consistency.csv','failures.json','twig-spatial.pdf','README.md']
if not (d/'camera.csv').is_file():reports.remove('camera.csv')
scripts='adaptive audit attitude calibration curves camera_offset check_imu common_shift density detrend diagnosis direction directions_control effects_local gravity_eval labels likelihood note offset overview peer perturb predict rays raycheck ray_stats replay restart reproduce test_local transfer triangulate vertical stereo_pairs'.split()
def checksum(k):return hashlib.sha256((d/k).read_bytes()).hexdigest()
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z, zipfile.ZipFile(d.parent/'twig-conditional-sources.zip') as old:
    def include(p):z.write(p,str(p.relative_to(root)))
    for key in old.namelist():
        if key.startswith("vio-track-influence/") and key.endswith('.py'):
            if (root/key).exists():z.write(root/key,key)
            else:z.writestr(key,old.read(key))
    for k in ['spatial.py','test_spatial.py','common_mode.py','test_common_mode.py','rectified_offset.py','test_rectified_offset.py','SPATIAL.md']:
        include(root/'vio-track-influence/tools/track_influence'/k)
    z.writestr('requirements.txt',old.read('requirements.txt'))
    z.write(d/'README.md','README.md')
    for k in scripts:include(d/(k+'.py'))
    for k in reports+['axis_pairs.csv','perturbed.csv','ref.npz','acc.npz','runs.zip','obs.zip','stage_ponds.zip','stage_sand.zip']:
        include(d/k)
    for k in ('sand','ponds'):
        for ext in ('.npz','-input.json','-fresh.npz'):include(d/(k+ext))
    for pat in ('*-imu.npz','*-disparity.npy','*.svg','n[0-9]*.zip'):
        for p in sorted(d.glob(pat)):include(p)
    for k in ['analyze.py','effects.py','endpoint.py','threshold/samples.npz']:include(d.parent/k)
    for k in ['local_probe.py','stabilized.py']:include(d.parent.parent/'usage'/k)
    for filename,tag in [('measurements.zip','-full/'),('final.zip','-shared/'),('threshold/runs.zip','-gate85/')]:
        p=(d.parent.parent if filename=='measurements.zip' else d.parent)/filename
        stream=io.BytesIO()
        with zipfile.ZipFile(p) as source,zipfile.ZipFile(stream,'w',zipfile.ZIP_DEFLATED) as dst:
            for k in source.namelist():
                if tag in k:dst.writestr(k,source.read(k))
        z.writestr(str(p.relative_to(root)),stream.getvalue())
with zipfile.ZipFile(target) as z:assert z.testzip() is None and len(z.namelist())==len(set(z.namelist()))
(d/'SHA256SUMS').write_text(''.join(checksum(k)+'  '+k+'\n' for k in reports+[target.name]))
print(target.stat().st_size)
