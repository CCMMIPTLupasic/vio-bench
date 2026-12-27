from pathlib import Path
r=Path.home()/'vb'
d=r/'balanced-20261213/balanced/tools/native_joint'
for p in d.glob('*stereo*py'):
 print(p.name)
 for k,l in enumerate(p.read_text().splitlines()):
  if any(s in l for s in ('cv2','sgbm','disparit','sigma','z_max')):print(k,l[:135])
