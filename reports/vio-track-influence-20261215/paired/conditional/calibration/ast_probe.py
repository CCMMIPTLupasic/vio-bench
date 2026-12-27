from pathlib import Path
import subprocess
subprocess.run([str(Path.home()/'mamba/envs/leap/bin/python'),'-c',"""
import ast,sys
from pathlib import Path
print(sys.version)
for p in ['talk-live-v3/m3ed/late/revision_ba.py','talk-live-v2/garden/fast/shared.py']:
 t=ast.parse((Path.home()/'vb'/p).read_text()); f=next(x for x in t.body if getattr(x,'name','')=='make_ba')
 for l in ast.unparse(f).splitlines():
  if any(k in l for k in ('revision.rows','revision.birth','alpha * w','target_prior if','revision.bind_objective')):print(repr(l)[:170])
"""],check=True)
