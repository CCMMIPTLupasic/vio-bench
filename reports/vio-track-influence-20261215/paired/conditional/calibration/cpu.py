import sys,json,zipfile
from pathlib import Path
k=sys.argv[1]
with zipfile.ZipFile(k+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('cpu.json',json.dumps(dict(key=k,args=sys.argv[2:sys.argv.index('--')])))
 for v in [sys.argv[2],'../night/ranges.py','../night/stereo_rect.py',*sys.argv[sys.argv.index('--')+1:]]:
  z.write(v,Path(v).name)
