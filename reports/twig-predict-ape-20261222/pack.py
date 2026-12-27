from pathlib import Path
import tempfile,subprocess,sys,hashlib,os,zipfile
from batch import splits
def assets():
    for pattern in ['*.py','*.md','*.txt','*.pdf','*.csv','tools/**/*.py']:
        for p in sorted(Path('.').glob(pattern)):
            if p.name not in ['nav.py','preview.py','compare.py','subset.py']:yield p
    for s in splits:
        for pat in ['clips.txt','inputs/*.npz','*.csv']:
            yield from sorted(Path(s).glob(pat))
def pack():
    target='TWIG-predict-APE.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED)as z:
        lines=[]
        for p in assets():
            blob=p.read_bytes()
            z.writestr(str(p),blob)
            lines.append(hashlib.sha256(blob).hexdigest()+'  '+str(p))
        z.writestr('SHA256SUMS','\n'.join(lines)+'\n')
    with tempfile.TemporaryDirectory()as d:
        with zipfile.ZipFile(target)as z:
            assert z.testzip() is None
            z.extractall(d)
        for line in lines:
            h,f=line.split('  ')
            assert hashlib.sha256((Path(d)/f).read_bytes()).hexdigest()==h,f
        if '--verify' in sys.argv:
            tables=[p for p in assets()if p.suffix=='.csv' and p.name!='curves.csv']
            for p in tables:(Path(d)/p).rename(Path(d)/(str(p)+'.expected'))
            subprocess.run([sys.executable,'recalc.py'],cwd=d,env=dict(os.environ,PYTHONPATH='',FRAMES='',LAST=''),check=True)
            for p in tables:
                if (Path(d)/p).read_bytes()!=p.read_bytes():raise ValueError(p)
            print('regenerated',len(tables),'tables, byte-identical')
        print('archive checked',len(lines))
if __name__=='__main__':pack()
