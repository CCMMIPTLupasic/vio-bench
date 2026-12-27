from pathlib import Path
import zipfile,os,hashlib,sys,tempfile,subprocess
with tempfile.TemporaryDirectory()as root:
    with zipfile.ZipFile('TWIG-fusion.zip')as z:z.extractall(root)
    root=Path(root)
    for line in (root/'SHA256SUMS').read_text().splitlines():
        h,f=line.split('  ',1)
        assert hashlib.sha256((root/f).read_bytes()).hexdigest()==h,f
    env=dict(os.environ,TWIG_FACTORS=str(root/'factors'),TWIG_OLD=str(root/'factors/upstream'),DEP=str(root/'deps'),PYTHONPATH='')
    def run(*cmd):subprocess.run([sys.executable,*cmd],cwd=root,env=env,check=True)
    for file in ('summarize.py','report.py','checks.py'):run(file)
    for f in ('metrics.csv','aggregate.csv','comparisons.csv'):
        assert (root/f).read_bytes()==Path(f).read_bytes(),f
    run('-c',"""from holdout import *
for n,mode in [('long','mask_equal'),('sand','joint_early20')]:
    x=cached(n)if n in TEST else load(n)
    if 'early'in mode:
        z=np.load('early/'+n+'.npz')
        x=(x[0],z['init'],*x[2:5],z['corr'],x[-1])
    v=run(n,mode,x,False)
    np.testing.assert_allclose(v['ape'],float(read('runs/'+n+'-'+mode)[0]['ape']),atol=1.e-7,rtol=0.)
""")
    print('pack OK',flush=True)
