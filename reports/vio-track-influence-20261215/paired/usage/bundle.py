from pathlib import Path
import zipfile,json,sys
run=sys.argv[1]
jobs=[(ds,m) for ds in ['m3ed','rosario'] for m in ['probe','shuffle','amplified','pooled']]
if len(sys.argv)>2:jobs=json.loads(sys.argv[2])
with zipfile.ZipFile('../jobs.zip') as old, zipfile.ZipFile(run+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in old.namelist():
  if name not in ('hook.py','jobs.json'):z.writestr(name,old.read(name))
 code=Path('hook.py').read_text()
 compile(code,'hook.py','exec')
 z.writestr('hook.py',code)
 z.writestr('jobs.json',json.dumps(jobs))
s=Path('../launch_retry.py').read_text().replace("r/'r6'","r/'"+run+"'").replace('if not deadline.exists(): deadline.write_text(str(time.time()+9*3600-120))','assert deadline.exists()')
Path('launch_'+run+'.py').write_text(s)
