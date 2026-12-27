from pathlib import Path
import zipfile,json
with zipfile.ZipFile('e2.zip') as source,zipfile.ZipFile('e3.zip','w',zipfile.ZIP_DEFLATED) as z:
 for k in source.namelist():
  if k not in ('jobs.json','hook.py'):z.writestr(k,source.read(k))
 src=source.read('hook.py').decode()
 src=src.replace("if mode.startswith(('permu','permB')):","if mode.startswith(('gateA','gateB')):").replace("mode.startswith('permB')","mode.startswith('gateB')").replace('int(mode[4:])','int(mode[-2:])')
 assert "int(mode.startswith('gateB'))" in src and "int(mode[-2:])" in src
 compile(src,'hook.py','exec')
 z.writestr('hook.py',src)
 jobs=[['m3ed','gate'+k] for k in ['50','75','85','92','A90','B90']]+[[ds,'gate90'] for ds in ['rosario','winter','summer','park','garden']]
 z.writestr('jobs.json',json.dumps(jobs))
Path('launch_e3.py').write_text(Path('launch_e1.py').read_text().replace("r/'e1'","r/'e3'"))
