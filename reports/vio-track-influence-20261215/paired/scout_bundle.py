from pathlib import Path
import tempfile,subprocess,sys,zipfile
d=Path(__file__).parent
repo=d.parents[2]/'vio-bench-scout'
with zipfile.ZipFile(d/'scout-replay.zip','w',zipfile.ZIP_DEFLATED) as z:
 for p in (repo/'tools/scout_live').glob('*'):
  if p.is_file():z.write(p,str(p.relative_to(repo)))
 z.write(repo/'tools/native_joint/reference-runtime-20261211.zip','tools/native_joint/reference-runtime-20261211.zip')
 z.writestr('requirements.txt','rosbags==0.9.23\nPyYAML\nscipy\nnumpy\nopencv-python-headless\npytest\n')
 z.writestr('README.md',(repo/'tools/scout_live/README.md').read_text())
with tempfile.TemporaryDirectory() as tmp:
 zipfile.ZipFile(d/'scout-replay.zip').extractall(tmp)
 subprocess.run([sys.executable,'-m','pytest','tools/scout_live','-q','--tb=short'],cwd=tmp,check=True)
