import os,hashlib,difflib,zipfile,csv,json
from pathlib import Path
here=Path(os.environ['DAY']);repo=Path(os.environ['REPO'])
out=Path.cwd().parent
live=Path('tools/native_joint')
pre=here.parent/live
patch=[]
for s in ('joint_packet.py','streaming.py','run_online.py','ONLINE.md','gravity_window.py','velocity_window.py','tilt_observer.py','test_velocity_window.py','test_observer_profile.py','OBSERVER.md','observer_profile.json','VELOCITY.md'):
 src=pre/s;dst=live/s
 patch.append(f'diff --git a/{dst} b/{dst}\n')
 if not src.exists():patch.append('new file mode 100644\n')
 patch.extend(difflib.unified_diff(src.read_text().splitlines(True) if src.exists() else [],(repo/dst).read_text().splitlines(True),f'a/{dst}' if src.exists() else '/dev/null',f'b/{dst}'))
(out/'TWIG-velocity.patch').write_text(''.join(patch))
manifest=[]
def put(z,file,arc):
    if str(arc) in z.namelist():raise ValueError(arc)
    data=file.read_bytes()
    manifest.append(hashlib.sha256(data).hexdigest()+'  '+str(arc)+'\n')
    z.writestr(str(arc),data,compress_type=zipfile.ZIP_STORED if file.suffix in ('.npz','.zip','.pdf') else zipfile.ZIP_DEFLATED,compresslevel=1)
with zipfile.ZipFile(out/'TWIG-VIO-sources.zip','w') as z:
 z.writestr('tools/__init__.py','')
 z.writestr('gpu/__init__.py','')
 for src in (repo/live).glob('*.py'):
    if not src.name.startswith('test_') or src.name in ('test_velocity_window.py','test_packet_scale.py','test_observer_profile.py'):put(z,src,live/src.name)
 for k in ('ONLINE.md','VELOCITY.md','OBSERVER.md','observer_profile.json'):put(z,repo/live/k,live/k)
 for f in pre.glob('*'):
    if f.is_file():put(z,f,Path('research/base')/live/f.name)
 z.writestr('research/base/tools/__init__.py','')
 for ext in ['*.py','*.cpp','*.freeze']:
    for src in here.glob(ext):
        if src.name in ('continuity_edit.py','note.py','profiles_note.py','closing.py'):continue
        put(z,src,'research/'+src.name)
 for src in (here/'support').glob('*.py'):put(z,src,src.name)
 for src in (here/'support/records').glob('*.npz'):put(z,src,'records/'+src.name)
 for k in ('current','joint','observer'):
    for src in (here/'frozen').glob('*-'+k+'.npz'):put(z,src,'frozen/'+src.name)
 for name in ['m3ed-main-input.npz','winter-main-input.npz','common.py','note.py','profiles_note.py','closing.py','validate3.py','controls.csv','frozen.csv','stream3.csv','steady.csv','pytest.log','continuity-tests.log','observer-final.log','confirm-summary.csv','coupling.csv']:put(z,here/name,name)
 put(z,here/'../../style.py','style.py')
 for src in (here/'article').glob('*.svg'):put(z,src,'figures/'+src.name)
 for n in ('APE.csv','TWIG-velocity.patch','TWIG-VIO-velocity.pdf'):put(z,out/n,n)
 for k in ['audit_gpu.py','validate_link.py','paired.py','remote_cases.py','sensor_check.py','link_sweep.py','contrast.py','accel_controls.py','history_check.py','common_shift_check.py','shrink.py','paired_link.py','choose.py','capture_hook.py','extras_for_reproduction.py','run.zip','pace.zip','extras.zip','captures.zip','continuity.zip','runs.zip','captured.zip','continuity-results.zip','gpu.csv','latency.csv','link-gpu.csv','contrast.csv','force.csv','sensor.csv','linktest.csv','link-verified.csv','shrink.csv','coherent-events.csv','shift-events.csv','observer-pairs.csv','observer-start-pairs.csv','link-pairs.csv','link_coherent.py','linkwhole-events.csv','tilt_check.py','tiltcheck.csv','tilt_evidence.py','tiltevidence.csv','tilt_match.py','tiltmatch.csv','tilt_recheck.py','support.csv','checkdv.csv','tilt_review.py','summarize.py','intervals.csv','spans.csv']:
    put(z,Path(k),'gpu/'+k)
 for name in ['frames.zip','detail.zip','gallery.py','explore.py','explore.tpl','integrity.py','Grass01-Grass02.pdf','Grass01-Grass02.html','reference.csv']:
    put(z,out/'grass'/name,'grass/'+name)
 for name in ['GPU-all.csv','summary.csv','horizons.csv','TWIG-VIO-Observer.zip']:put(z,out/name,name)
 put(z,out/'grass'/'reference.csv','gpu/reference.csv')
 put(z,out/'horizons.csv','gpu/horizons.csv')
 for k in ('verify.py','README.md'):put(z,Path(k),k)
 z.writestr('MANIFEST.sha256',''.join(manifest))
