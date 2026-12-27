from pathlib import Path
r=Path.home()/'vb'
for d in [r/'leapvo',r/'joint-native-packet-20261212/runtime',r/'balanced-20261213/balanced/tools/native_joint',r/'talk-live-v3/m3ed/late']:
 for f in d.rglob('*.py'):
  if '.git' in str(f) or 'vendor' in str(f):continue
  t=f.read_text(errors='ignore')
  k=t.find('def init_motion(')
  if k>=0:print(f.name,t[k:k+670])
