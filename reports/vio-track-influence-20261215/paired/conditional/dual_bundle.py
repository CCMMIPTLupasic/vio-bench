from pathlib import Path
import zipfile,sys,json
run=sys.argv[1]
jobs=json.loads(sys.argv[2])
with zipfile.ZipFile('c1.zip') as source,zipfile.ZipFile(run+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py','runner.py'):z.writestr(k,source.read(k))
 z.writestr('jobs.json',json.dumps(jobs))
 text=Path('shared.py').read_text()
 compile(text,'hook.py','exec')
 z.writestr('hook.py',text)
 s=source.read('runner.py').decode().replace("if mode=='diagnostic':job['outputs'].append(str(target/'conditional.npz'))","job['outputs']+=[str(target/f) for f in ('groups.txt','pooled.txt')]").replace("if mode=='diagnostic':shutil.copyfile(tmp/'conditional.npz',target/'conditional.npz')","for file in ('groups.txt','pooled.txt'):shutil.copyfile(tmp/file,target/file)")
 compile(s,'runner.py','exec')
 z.writestr('runner.py',s)
Path('launch_'+run+'.py').write_text(Path('launch_c1.py').read_text().replace("r/'c1'","r/'"+run+"'"))
