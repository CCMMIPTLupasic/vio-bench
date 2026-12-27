from pathlib import Path
import json
r=Path.home()/'vb/joint-revision-cross-20261212/configs/park.json'
print({k:v if len(str(v))<100 else '...' for k,v in json.loads(r.read_text()).items()})
