"""Print install commands; only --execute installs into a new isolated venv."""
import argparse,json,shlex,subprocess
from pathlib import Path


def commands(python,venv):
    venv=Path(venv).absolute();target=str(venv/'bin/python')
    return [[python,'-m','venv',str(venv)],
        [target,'-m','pip','install','pip==25.3','setuptools==70.3.0'],
        [target,'-m','pip','install','torch==2.8.0','torchvision==0.23.0','--index-url','https://download.pytorch.org/whl/cu128'],
        [target,'-m','pip','install','-r',str(Path(__file__).with_name('requirements-gpu.txt'))]]


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--python',default='python3')
    ap.add_argument('--venv',default=str(Path(__file__).resolve().parents[2]/'.venv-trackers'))
    ap.add_argument('--execute',action='store_true');a=ap.parse_args()
    steps=commands(a.python,a.venv)
    for step in steps:print(shlex.join(step),flush=True)
    if a.execute:
        if Path(a.venv).exists():raise ValueError('Refusing to overwrite an existing Python environment')
        subprocess.run([a.python,'-c','import sys; assert (3,10)<=sys.version_info[:2]<=(3,12), "Use Python3.10-3.12"'],check=True)
        for step in steps:subprocess.run(step,check=True)
