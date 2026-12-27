from pathlib import Path
import zipfile,sys,json
r=Path.home()/'vb'
with zipfile.ZipFile(sys.stdout.buffer,'w',compression=zipfile.ZIP_DEFLATED) as out:
 for folder in ['joint-native-packet-20261212/runtime','talk-live-v2/park/fast','talk-live-v3/m3ed/late','joint-revision-cross-20261212/late']:
  for p in (r/folder).glob('*.py'):
   out.write(p,folder+'/'+p.name)
 for p in (r/'balanced-20261213/balanced').glob('*.py'):out.write(p,'balanced/'+p.name)
