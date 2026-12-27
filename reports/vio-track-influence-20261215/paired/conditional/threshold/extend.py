from pathlib import Path
import zipfile,json
with zipfile.ZipFile('e1.zip') as source,zipfile.ZipFile('e2.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py'):
   z.writestr(k,source.read(k).replace(b'phase-right',b'power-right') if k.endswith('.py') else source.read(k))
 src=source.read('hook.py').decode()
 src=src.replace("if mode.startswith('permu'):","if mode.startswith(('permu','permB')):").replace("trust,0)","trust,int(mode.startswith('permB')))").replace("('power','permu','gate')","('power','permu','permB','gate')")
 assert "int(mode.startswith('permB'))" in src
 compile(src,'hook.py','exec')
 z.writestr('hook.py',src)
 jobs=[['m3ed','permu8'],['m3ed','permB8']]+[[ds,'power8'] for ds in ['rosario','winter','summer','park','garden']]
 z.writestr('jobs.json',json.dumps(jobs))
Path('launch_e2.py').write_text(Path('launch_e1.py').read_text().replace("r/'e1'","r/'e2'"))
