import os,tempfile,subprocess,sys
from pathlib import Path
import shutil
files=['axes','graph','common','stats','ape_metric','attribution','residual','contrast','experiment','replace','threshold','select_control','check','replay']
with tempfile.TemporaryDirectory() as td:
    for s in files:shutil.copyfile(s+'.py',td+'/'+s+'.py')
    for s in ['inputs','tools']:shutil.copytree(s,td+'/'+s)
    env=dict(os.environ,PYTHONPATH='',FRAMES='',CACHE='')
    (Path(td)/'report.py').write_text('')
    subprocess.run([sys.executable,'replay.py'],env=env,check=True,cwd=td)
    for f in Path('.').glob('*.csv'):
        assert f.read_bytes()==(Path(td)/f).read_bytes(),f
        print('identical:',f)
