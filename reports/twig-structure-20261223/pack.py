from launch import series
from pathlib import Path
import zipfile
code=[];data=[]
for pat in ['*.py','tools/**/*.py','*.csv','*.md','requirements.txt','*.pdf','observer/*.py','observer/*.csv','observer/tools/**/*.py','observer/tools/native_joint/observer_profile.json']:
    code+=list(Path().glob(pat))
for s in series:
    for pat in ('inputs/*.npz','samples/*.npz','repeat/*.npz'):
        data+=list(Path(s).glob(pat))
    code+=[Path(s)/'clips.txt']
data+=list(Path('observer/data').glob('*.npz'))
for name,files in [('TWIG-structure-code',code),('TWIG-structure-inputs',data)]:
    with zipfile.ZipFile(name+'.zip','w',zipfile.ZIP_DEFLATED)as z:
        for path in sorted(files):
            if path.name.startswith('test_') and path.name not in ('test_joint_packet.py','test_packet_scale.py'):continue
            if 'study_20261211' in str(path):continue
            z.write(path)
    with zipfile.ZipFile(name+'.zip') as z:assert z.testzip() is None
