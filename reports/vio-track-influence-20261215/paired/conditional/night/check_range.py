from pathlib import Path
import subprocess,sys,os
env=dict(os.environ,PYTHONPATH=str(Path.home()/'vb/native-lk-e0b9-20261129/deps'),PYTHONDONTWRITEBYTECODE='1')
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-'],input=sys.stdin.buffer.read(),env=env,check=True)
