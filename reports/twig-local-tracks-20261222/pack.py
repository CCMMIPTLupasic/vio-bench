from pathlib import Path
import hashlib,zipfile,sys,tempfile,os,subprocess
def files():
    for pattern in ['*.py','*.csv','inputs/*','validate/inputs/*','validate/*.csv','tools/**/*.py','*.md','*.txt','validate/clips.txt','TWIG-local-tracks.pdf']:
        for p in sorted(Path('.').glob(pattern)):
            if str(p) not in ('sensitivity.py','preview.py'):yield p
def pack():
    target='TWIG-local-tracks.zip'
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED)as z:
        lines=[]
        for p in files():
            data=p.read_bytes()
            z.writestr(str(p),data)
            lines.append(hashlib.sha256(data).hexdigest()+'  '+str(p))
        z.writestr('SHA256SUMS','\n'.join(lines)+'\n')
    with tempfile.TemporaryDirectory() as td:
        with zipfile.ZipFile(target)as z:
            assert z.testzip() is None
            z.extractall(td)
        for line in lines:
            h,f=line.split('  ')
            assert hashlib.sha256((Path(td)/f).read_bytes()).hexdigest()==h,f
        if '--verify' in sys.argv:
            tables=[p for p in files() if p.suffix=='.csv']
            for p in tables:(Path(td)/p).rename(Path(td)/(str(p)+'.expected'))
            subprocess.run([sys.executable,'replay.py'],env=dict(os.environ,PYTHONPATH='',FRAMES='',LAST='',PRE=''),check=True,cwd=td)
            for p in tables:
                assert (Path(td)/p).read_bytes()==p.read_bytes(),p
            print('Regenerated',len(tables),'CSV files, byte-identical')
        print('Archive verified',len(lines),'files')
if __name__=='__main__':pack()
