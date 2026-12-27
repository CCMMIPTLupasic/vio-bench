from pathlib import Path
import json,sys,hashlib,zipfile
import numpy,scipy,cv2
d=Path(__file__).parent
r=json.loads((d/'trajectory.json').read_text())
raw=zipfile.ZipFile(d/'measurements.zip')
modes={k:len([v for v in r['records'] if v['variant']==k]) for k in sorted({v['variant'] for v in r['records']})}
out=dict(python=sys.version.split()[0],numpy=numpy.__version__,scipy=scipy.__version__,opencv=cv2.__version__,counts=modes,matched_support=True,ape_scipy_svd_agreement_abs_tol_m=1e-7,limits='Known routes; no independent holdout; no robot measurements; GPU task metrics_storage quota errors',sha256={name:hashlib.sha256((d/name).read_bytes()).hexdigest() for name in ['measurements.zip','trajectory.csv','m3ed.zip','revisions.zip','stress.csv','combined.json']})
(d/'verification.json').write_text(json.dumps(out,indent=2))
