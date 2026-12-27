import os,time,subprocess,sys,zipfile
from pathlib import Path
for spec in Path('clips.txt').read_text().split():
    n,s,num=spec.split(':')
    p=Path('runs')/(n+'-'+s)/f'{int(num)-10:04d}.npz'
    while not p.is_file() or not zipfile.is_zipfile(p):
        time.sleep(2)
    if not Path('inputs/'+n+'.npz').exists():subprocess.run([sys.executable,'prepare.py',spec],check=True)
    subprocess.run([sys.executable,'evaluate.py',n],check=True)
