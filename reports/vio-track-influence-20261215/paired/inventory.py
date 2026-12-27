from pathlib import Path
import shutil
r=Path.home()/'vb'
print(shutil.disk_usage(r))
for d in ['balanced-20261213','joint-revision-cross-20261212','talk-live-v2','talk-live-v3','joint-native-packet-20261212','track-geometry-20261211-090236/captures']:
 p=r/d
 print(d,[x.name for x in p.iterdir()][:30] if p.is_dir() else '-')
 for c in p.glob('*/vo/track_cache'):
  print(c.parent.parent.name,len(list(c.glob('frame*'))))
print('ClearML config present:',(Path.home()/'clearml.conf').exists())
