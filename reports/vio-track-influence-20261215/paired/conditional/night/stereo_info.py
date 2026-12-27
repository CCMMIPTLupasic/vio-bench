from pathlib import Path
import json
r=Path.home()/'vb'
d=r/'tracked-depth-bench-20261116/runs/prepared/m3ed'
s=r/'twig-spatial-20261216'
for k in [d,s/'m3ed-sand/images']:
 print(k,(k/'intrinsics.yaml').read_text()[:620])
 m=json.loads((k/'depth-manifest.json').read_text())
 print(m["source"])
 print(json.load(open(k/'gyro.json' if (k/'gyro.json').exists() else r/'joint-revision-cross-20261212/configs/m3ed.json')))
for path in [s/'n6/m3ed-singleNormalized',s/'n14/sand-balanced']:
 cmd=json.load(open(path/'protocol.json'))['job']['argv']
 print({x:y for x,y in zip(cmd,cmd[1:]) if x.startswith('--') and '/' not in y})
