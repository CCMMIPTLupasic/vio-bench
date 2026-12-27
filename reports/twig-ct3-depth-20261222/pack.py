import os,hashlib,zipfile,sys,tempfile,subprocess
from pathlib import Path
out='TWIG-depth-tracker.zip'
tables='attribution contrast depth factorial replace residual selection threshold'.split()
files=[i+'.csv'for i in tables]+['requirements.txt','TWIG-depth-tracker.pdf','README.md','verify.log',
'tools/__init__.py','tools/native_joint/__init__.py','tools/native_joint/motion_bias.py']
files+=sorted(str(p)for p in Path('.').glob('*.py') if p.name not in ['finish_download.py','preview.py','direction.py','model.py'])
files+=sorted(str(p)for p in Path('inputs').glob('*'))
with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED)as z:
    lines=[]
    for f in files:
        data=Path(f).read_bytes()
        z.writestr(f,data)
        lines.append(hashlib.sha256(data).hexdigest()+'  '+f)
    z.writestr('SHA256SUMS','\n'.join(lines)+'\n')
if True:
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(out)as z:z.extractall(td)
        for line in lines:
            h,f=line.split('  ')
            assert hashlib.sha256((Path(td)/f).read_bytes()).hexdigest()==h
        subprocess.run([sys.executable,'report.py'],env=dict(os.environ,PYTHONPATH=''),check=True,cwd=td)
        subprocess.run([sys.executable,'-m','pytest','-q','check.py'],env=dict(os.environ,PYTHONPATH=''),check=True,cwd=td)
        for k in tables:
            f=k+'.csv'
            assert (Path(td)/f).read_bytes()==Path(f).read_bytes(),f
        print('Archive OK. Identical CSV files:',len(tables))
