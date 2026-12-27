from pathlib import Path
import json,time
d=Path.home()/'vb/twig-spatial-20261216'
for k in range(26,48):
 p=d/('n'+str(k))
 if not p.exists():continue
 a=[json.load(open(f)) for f in p.glob('*/state.json')]
 if not a:continue
 print(k,a[0]['ds'],len(a),round(sum(r.get('wall_s',0) for r in a)),*[next((round(q['APE'],4) for q in a if q['variant']==m and q['status']=='done'),'...') for m in ['balanced','singleNormalized','singleGuard','dualGuard']])
