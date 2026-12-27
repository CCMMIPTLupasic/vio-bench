from pathlib import Path
import zipfile,os,hashlib,sys,tempfile,subprocess
with tempfile.TemporaryDirectory()as root:
    with zipfile.ZipFile('TWIG-dependencies.zip')as z:z.extractall(root)
    root=Path(root)
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
    env=dict(os.environ,TWIG_FACTORS=str(root/'factors'),TWIG_OLD=str(root/'factors/upstream'),PREV=str(root/'previous'))
    def run(*cmd):subprocess.run([sys.executable,*cmd],cwd=root,env=env,check=True)
    for file in ('radius.py','isolate.py','report.py','viewer.py'):run(file)
    for f in ('TWIG-clouds.html','effects.csv','summary.csv','depth_radii.csv'):
        assert (root/f).read_bytes()==Path(f).read_bytes(),f
    print('HTML PDF results OK',flush=True)
    run('-c',"import depth_ape as d; d.run('m3ed');d.wide_run=True;d.folder='sweep/';d.run('easy2')")
    for f in ('matched/m3ed.csv','sweep/easy2.csv'):
        assert (root/f).read_bytes()==Path(f).read_bytes(),f
    print('APE ok',flush=True)
