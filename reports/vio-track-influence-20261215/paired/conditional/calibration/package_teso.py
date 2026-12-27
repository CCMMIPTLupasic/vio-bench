import json,zipfile,sys
from pathlib import Path
src=Path('TESO-main')
name=sys.argv[1]
with zipfile.ZipFile(name+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 z.writestr('cpu.json',json.dumps(dict(key=name,args=['teso_probe.py','m3ed','sand','ponds'])))
 for f in ['FeatureExtraction.py','EssentialMatrixManifold.py','SGDSchaulEssentialManifold.py']:z.write(src/'inference/include'/f,f)
 z.write('teso_probe.py')
 z.writestr('license.json',json.dumps({'authors':'Jaroslav Moravec, Radim Sara, Akihiro Sugimoto','url':'https://github.com/moravecj/TESO','license':(src/'LICENSE').read_text()}))
