from pathlib import Path
import json
r=Path.home()/'vb'
ident=r/'twig-spatial-20261216'
f=r/'balanced-20261213/balanced/tools/native_joint/run_online.py'
print(f.read_text()[4350:7340])
p=r/'balanced-20261213/balanced/tools/native_joint/stereo_input.py'
print(p.read_text()[-480:])
for p in [ident/'n6/m3ed-singleNormalized',ident/'n14/sand-balanced']:
 x=json.load(open(p/'result.json'))
 print(str(x['profile'])[-440:])
