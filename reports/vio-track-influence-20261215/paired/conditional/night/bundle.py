from pathlib import Path
import zipfile,json,sys
run=sys.argv[1]
jobs=json.loads(sys.argv[2])
capture=jobs[0][1]=='capture'
src=Path('capture.py' if capture else 'model.py').read_text()
compile(src,'hook.py','exec')
with zipfile.ZipFile('../g1.zip') as source,zipfile.ZipFile(run+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py','runner.py'):z.writestr(k,source.read(k))
 z.writestr('hook.py',src)
 z.writestr('jobs.json',json.dumps(jobs))
 s=source.read('runner.py').decode().replace('twig-weights-20261215','twig-spatial-20261216')
 if capture:
  s=s.replace("('groups.txt','pooled.txt')","('fresh.npz',)")
 assert "fresh.npz" in s if capture else True
 compile(s,'runner.py','exec')
 z.writestr('runner.py',s)
Path('launch_'+run+'.py').write_text(Path('../launch_g1.py').read_text().replace('twig-ablation-20261215','twig-spatial-20261216').replace("r/'g1'","r/'"+run+"'"))
