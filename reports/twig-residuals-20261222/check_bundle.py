from tempfile import TemporaryDirectory
import zipfile,os,sys,subprocess,hashlib
from pathlib import Path
with TemporaryDirectory()as root:
    with zipfile.ZipFile('TWIG-residuals.zip')as z:z.extractall(root)
    root=Path(root)
    for r in (root/'SHA256SUMS').read_text().splitlines():
        h,n=r.split('  ',1)
        assert hashlib.sha256((root/n).read_bytes()).hexdigest()==h,n
    env=dict(os.environ,TWIG_FACTORS=str(root/'factors'),TWIG_OLD=str(root/'factors/upstream'))
    def run(*cmd):subprocess.run([sys.executable,*cmd],cwd=root,env=env,check=True,stdout=subprocess.DEVNULL)
    run('prepare.py');run('make_html.py')
    assert (root/'TWIG-explore.html').read_bytes()==Path('TWIG-explore.html').read_bytes()
    run('report.py')
    print('plots ok',flush=True)
    run('middle.py');run('likelihood.py')
    run('-c',"import transfer_klt as t,series as s; t.one('sand');t.one('easy2');s.process('m3ed');s.euroc()")
    print('transfer and series ok',flush=True)
