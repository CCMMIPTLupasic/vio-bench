"""Bundle this experiment, preprocessed observations and CPU replay dependencies."""
from pathlib import Path
import tempfile,subprocess,os,sys,hashlib
from zipfile import ZipFile,ZIP_DEFLATED,ZIP_STORED
def add(zipf,f,key):
    zipf.write(f,key,compress_type=ZIP_STORED if f.suffix=='.npz' else ZIP_DEFLATED)
def pack(mode='replay'):
    dest='TWIG-factors-'+mode+'.zip'
    pats=['requirements.txt','*.py','*.csv','*.json','*.md','*.pdf','protocol.sha256','tests.log','rig/*.py','external/*.py','external/frames/*/*.json']
    if mode=='replay':
        pats+=['predictive/*.npz','inputs_meta/*.json','inputs_meta/*/*.json','inputs_meta/*/*.npz','bias_obs/*.npy','angular/*.npz','clocks/*.npz','optical/*.npz','signals/*.npz','lateral/*.npz','clock_trials/*.npz','effects/*.npz','held/*.npz','held/*.npy','held/*.csv','rebuild/*-base.npz','rebuild/*.csv','sensitivity/*.npz','sensitivity/*-0000.csv','external/frames/*/*npz']
    with ZipFile(dest,'w')as z:
        for pat in pats:
            for f in sorted(Path('.').glob(pat)):add(z,f,f)
        if mode=='replay':
            old=Path(os.environ.get('TWIG_OLD','../twig-prob-20261221'))
            for f in (old/'extra').glob('spot_*.npz'):add(z,f,'upstream/extra/'+f.name)
            with ZipFile(old/'TWIG-probability.zip')as v:
                for s in v.namelist():
                    if s.endswith(('.py','.json','.csv','.npz','.npy','.md')):
                        assert '..' not in Path(s).parts and not s.startswith('/')
                        z.writestr('upstream/'+s,v.read(s),compress_type=ZIP_STORED if s.endswith('.npz') else ZIP_DEFLATED)
    with ZipFile(dest)as z:
        assert not z.testzip()
        print(dest,len(z.namelist()),Path(dest).stat().st_size,flush=True)
        if mode=='replay'and 'test'in sys.argv:
            with tempfile.TemporaryDirectory(dir='.')as d:
                z.extractall(d)
                root=Path(d).resolve()
                e=dict(os.environ,TWIG_OLD=str(root/'upstream'),MPLCONFIGDIR=str(root/'.mpl'))
                for cmd in [['audit.py'],['-Werror','math_tests.py'],['check_clock.py'],['check_adapter.py'],['-Werror','separability.py'],['reproduce.py'],['verify_main.py'],['replay_stream.py'],['decompose.py'],['evidence.py'],['report.py'],['preview.py'],['theory_pdf.py']]:
                    subprocess.run([sys.executable,*cmd],env=e,cwd=d,check=True)
    return dest
if __name__=='__main__':
    files=[pack('code'),pack('replay')]
    with open('exports.sha256','w')as f:
        for n in files+['TWIG-factors.pdf','TWIG-theory.pdf','THEORY.md']:print(hashlib.sha256(Path(n).read_bytes()).hexdigest(),n,sep="  ",file=f)
