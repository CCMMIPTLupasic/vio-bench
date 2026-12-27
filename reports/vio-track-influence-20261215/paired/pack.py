from pathlib import Path
import json,zipfile,numpy as np,io,sys
d=Path(__file__).resolve().parent
repo=d.parents[2]/'vio-track-influence'
ds=['m3ed','rosario','winter','summer','park','garden']
modes=['groups','full','student','spread','ct3','l2']
jobs=[(case,m) for case in ds for m in modes[:2]]+[(case,m) for case in ds for m in modes[2:4]]+[(case,m) for m in modes[4:] for case in ds]
if len(sys.argv)>1:jobs=json.loads(Path(sys.argv[1]).read_text())
s=(d/'ref/balanced/start.py').read_text().replace("sys.path.insert(0,str(Path(__file__).parent))","sys.path.insert(0,str(Path.home()/'vb/balanced-20261213/balanced'))")
s=s.replace(" from tools.native_joint.run_online import main"," import hook\n hook.install(os.environ['ABLATE'])\n from tools.native_joint.run_online import main")
s=s.replace("Path((Path.home()/'vb/balanced-20261213/rightimages/ramdir').read_text())/s['ds']/'data'","Path((Path(__file__).parent.parent/(s['ds']+'.ready')).read_text())")
compile(s,'start.py','exec')
with zipfile.ZipFile(d/'jobs.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in ('runner.py','hook.py'):
  compile((d/name).read_text(),name,'exec')
  z.write(d/name,name)
 z.writestr('jobs.json',json.dumps(jobs))
 z.writestr('start.py',s)
 for f in ['gpu_handoff/tracking_log.py','native_joint/evaluation.py']:z.write(repo/'tools'/f,Path(f).name)
 for case in ds:
  with np.load(d.parents[1]/'vio-window-study-20261212'/(case+'.npz')) as data:
   b=io.BytesIO();np.savez(b,gt=data['gt'],lever=data['lever']);z.writestr(case+'.npz',b.getvalue())
