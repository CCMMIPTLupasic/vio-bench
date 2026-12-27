import os,hashlib,zipfile,sys,tempfile,subprocess
from pathlib import Path
out='TWIG-transfer.zip'
tables='results diagnose controls alternative'.split()
files=['TWIG-transfer.pdf','README.md','protocol.md','TWIG-KLT-transfer.patch','clips.txt','sources.sha256','inference.log','requirements.txt']
for pat in ('*.csv','*.py','inputs/*','runs/*/*.npz','tools/**/*.py','paths-*.npz','hybrid-*.npz'):
    files.extend(sorted(str(p)for p in Path('.').glob(pat)if p.name not in ['monitor.py','preview.py','make_patch.py','gate_check.py']))
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED)as z:
    lines=[]
    for f in files:
        data=Path(f).read_bytes()
        z.writestr(f,data)
        lines.append(hashlib.sha256(data).hexdigest()+'  '+f)
    z.writestr('SHA256SUMS','\n'.join(lines)+'\n')
with tempfile.TemporaryDirectory() as td:
    with zipfile.ZipFile(out)as z:z.extractall(td)
    for line in lines:
        h,f=line.split('  ')
        assert hashlib.sha256((Path(td)/f).read_bytes()).hexdigest()==h
    cmd='replay.py' if '--full' in sys.argv else 'report.py'
    subprocess.run([sys.executable,cmd],env=dict(os.environ,PYTHONPATH='',FRAMES='',CACHE=''),check=True,cwd=td)
    for k in tables:
        f=k+'.csv'
        assert (Path(td)/f).read_bytes()==Path(f).read_bytes(),f
    print('Archive OK:',len(files),'files, CSV:',len(tables))
