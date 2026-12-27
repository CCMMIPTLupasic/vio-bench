import os,subprocess,sys,hashlib,zipfile,tempfile,shutil,re
from pathlib import Path
src=Path('../src/joint')
files=['runs.zip','base.zip','n1.zip','n2.zip','n3.zip','n4.zip','audit.py','analyze_run.py','style.py','figure.py','comparison.csv','errors.npz','twig-gyro-groups.pdf','README.md','smoke.py','hook.py','guard.py','bias_tracks.py','models.py','probe.log','pilot.py','rays.py','extract.py']
include={k:Path(k) for k in files}
for k in ['motion_groups.py','packet_motion.py','short_window.py','paired_depth.py']:
    include['src/joint/'+k]=src/k
for pat in ['*-probe.csv','*.svg']:
    for f in Path('.').glob(pat):include[f.name]=f
archive='twig-gyro-groups-sources.zip'
with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
    sums=[]
    for name,p in include.items():
        raw=p.read_bytes()
        z.writestr(name,raw)
        sums.append(hashlib.sha256(raw).hexdigest()+'  '+name+'\n')
    z.writestr('FILES.sha256',''.join(sums))
with tempfile.TemporaryDirectory() as work:
    with zipfile.ZipFile(archive) as z:
        assert z.testzip() is None
        z.extractall(work)
    with open('verify.log','w') as stream:
        for arguments in [['audit.py','runs.zip'],['figure.py'],['smoke.py']]:
            subprocess.run([sys.executable,*arguments],cwd=work,check=True,stdout=stream,stderr=subprocess.STDOUT)
    assert (Path(work)/'comparison.csv').read_bytes()==Path('comparison.csv').read_bytes()
print('Verified',len(include),'files')
