from pathlib import Path
import sys,zipfile,io
r=Path.home()/'vb'
z=io.BytesIO()
with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
 for name,path in [('late','talk-live-v3/m3ed/late'),('joint','balanced-20261213/balanced/tools/native_joint'),('runtime','joint-native-packet-20261212/runtime')]:
  p=r/path
  for a in p.glob('*.py'):
   if a.stat().st_size<250000:f.write(a,name+'/'+a.name)
sys.stdout.buffer.write(z.getvalue())
