"""Reproducible source bundle using paths relative to reports/."""
from inputs import *
import hashlib
from data import runs
here=Path(__file__).resolve().parent
base=here.parent
archive=here/'TWIG-stereo-sources.zip'
active=base.parent/'vio-bench-m3ed-direction'
if not (active/'tools/native_joint/velocity_window.py').is_file():active=here/'checkout-source'
paths=set()
def add(x):paths.add(x)
def many(folder,pattern):paths.update(folder.glob(pattern))
for pattern in ('*.py','TWIG-Sand.html','explore-template.html','strict_timing/*.npz','paths/*-strict.npz','gated_turn/*.npz','verify_candidate.sh','requirements.txt','klt_turn/*.npz','paths/*-candidate.npz','*.csv','*.sha256','*-input.json','*.md','TWIG-*.patch','TWIG-stereo.pdf','addon/*.py','frames/*/*.json','frames/*/*.npz','signals/*.npz','camera/*.npz','paths/*-extended*.npz','paths/*-release*.npz','paths/*-mix-soft.npz','paths/*-rule-*.npz','paths/*-smooth-*.npz','feature/tree-*.npz','feature/*-clahe.npz','spot/*-rescue20.npz','spot/*-contrast.npz','blend/*-half.npz','blend_safe/*-both.npz','klt/*-clean.npz','spot/*-plain.npz','fresh/*.npz','paced/*.npy'):
    many(here,pattern)
for name in ['state.md','deliver.py','make_hybrid.py','adaptive.py','stereo_runtime.py','live.py','stream_check.py','advance.py','aftercity.py','diagnose.py','paired.py','pace_after.py','metric_stereo.py']:
    paths.discard(here/name)
for name in ('confirm','diversity','novel','smooth','spatial','hybrid-stress'):many(here/name,'*.json')
for name in ('camera','klt','contrast','contrast_camera','rescue','spot','feature','fresh','gate_camera','direct','yaw','paced'):many(here/name,'*.csv')
many(here/'klt','*.stats')
from sand_explorer import frames as gallery
for idx in gallery:add(here/f'frames/sand/{idx:05d}-0.png')
for name in ('sand/00625','sand/00230','penno_night/00165','spot_hard/00236'):add(here/'frames'/(name+'-0.png'))
for name in ('candidate-verify.log','turn-verify.log','raw-audit.log','workspace-check.log','verify.log','tree-eval.log','prepare.log','release-final.log'):
    if (here/name).exists():add(here/name)
for name in ('data.py','experiment_offset.py','offset.py'):add(base/'twig-disparity-20261220'/name)
for name in ('replay.py','scale_bias.py'):add(base/'twig-scale-20261220'/name)
for n in e.routes:add(base/'twig-imu-20261220/inputs'/(n+'.npz'))
for n in e.routes[:6]:
    add(e.root/'data/records'/(n+'.npz'));add(e.root/'data/frozen'/(n+'-main-observer.npz'))
for name in ('experiment.py','matching.py','plan.py','audit.py'):add(e.root/name)
for name in ('observer.lock.json','walkthrough.py','results.csv'):add(e.src/name)
many(e.src,'tools/**/*.py')
for name in ('bias_tracks.py','metric_offset.py'):add(cal/name)
hashes=[]
def put(z,path,content):
    if path.endswith('.py'):compile(content,path,'exec')
    if not path.endswith(('.zip','.npz','.png','.pdf','.npy')):
        content=content.replace(str(here).encode(),b'.')
    hashes.append(hashlib.sha256(content).hexdigest()+'  '+path)
    z.writestr(path,content)
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=2) as z:
    for x in sorted(paths):put(z,str(x.relative_to(base)),x.read_bytes())
    buf=io.BytesIO()
    with zipfile.ZipFile(cal/'final.zip') as ar,zipfile.ZipFile(buf,'w',zipfile.ZIP_DEFLATED) as sub:
        for n in runs:
            for variant in ('Six','Rot'):
                path=f'c{runs[n][0]}/{n}-singleMetric{variant}/offset.txt'
                if path in ar.namelist():sub.writestr(path,ar.read(path))
    put(z,str((cal/'final.zip').relative_to(base)),buf.getvalue())
    proj=active/'tools/native_joint'
    for x in [active/'tools/__init__.py',*proj.glob('*.py'),*proj.glob('reference-*.zip'),proj/'observer_profile.json']:
        if x.exists():put(z,str(Path(here.name)/'checkout-source'/x.relative_to(active)),x.read_bytes())
    z.writestr('SHA256SUMS','\n'.join(hashes)+'\n')
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(set(z.namelist()))==len(z.namelist())
    print(len(z.namelist()),archive.stat().st_size)
