from pathlib import Path
r=Path.home()/'vb'
for folder in [r/'balanced-20261213/balanced/tools/native_joint',r/'joint-native-packet-20261212/runtime',r/'talk-live-v3/m3ed/late']:
 for p in folder.rglob('*.py'):
  if 'vendor' in str(p) or 'deps' in str(p):continue
  for i,l in enumerate(p.read_text().splitlines()):
   if any(k in l for k in ('symlink','relative_to(root','resolve().parent !=','relative_to(asl','is_relative_to(')):print(p.name,i,l[:100])
