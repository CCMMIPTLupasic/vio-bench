from pathlib import Path
import difflib,zipfile
src=Path('../../vio-bench-m3ed-direction')
files=['prepare_online.py','run_online.py','revision_model.py','test_run_online.py','test_revision_model.py','ONLINE.md']
with open('TWIG-early-stereo.patch','w') as stream:
    for f in files:
        relative='tools/native_joint/'+f
        old=Path('original_'+('revision.py' if f=='revision_model.py' else f))
        stream.writelines(difflib.unified_diff(old.read_text().splitlines(True),(src/relative).read_text().splitlines(True),'a/'+relative,'b/'+relative))
with zipfile.ZipFile('TWIG-early-stereo.zip','w',zipfile.ZIP_DEFLATED) as z:
    for pattern in ('*.py','*.csv','windows/*/*.npz','inputs/*.npz','paths/*_rolling*.npy','run.sh','requirements.txt','TWIG-early-stereo.patch','README.md'):
        for p in sorted(Path('.').glob(pattern)):
            if not p.name.startswith('original_') and p.name!='package.py': z.write(p)
    for name in ['__init__','motion_bias','revisions_torch','uncertainty','uncertainty_torch','revision_model']:
        relative='tools/native_joint/'+name+'.py'
        z.write(src/relative,relative)
    z.writestr('tools/__init__.py','')
