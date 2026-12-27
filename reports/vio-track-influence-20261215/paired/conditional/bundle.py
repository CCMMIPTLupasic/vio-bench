from pathlib import Path
import zipfile,json,sys
run=sys.argv[1]
jobs=json.loads(sys.argv[2])
with zipfile.ZipFile('../jobs.zip') as old,zipfile.ZipFile(run+'.zip','w',zipfile.ZIP_DEFLATED) as z:
 for name in old.namelist():
  if name not in ('jobs.json','hook.py','runner.py','start.py'):z.writestr(name,old.read(name))
 for name in ['hook.py','pose_pass.py']:
  text=Path(name).read_text()
  compile(text,name,'exec')
  z.writestr(name,text)
 z.writestr('jobs.json',json.dumps(jobs))
 t=old.read('start.py').decode().replace("Path(__file__).parent.parent/(s['ds']+'.ready')","Path(__file__).parent.parent/'phase-right'/(s['ds']+'.ready')")
 assert 'phase-right' in t
 z.writestr('start.py',t)
 s=old.read('runner.py').decode().replace("dst.parent/(ds+'.ready')","dst.parent/'phase-right'/(ds+'.ready')").replace("dst.parent/(c+'.ready')","dst.parent/'phase-right'/(c+'.ready')")
 s=s.replace("    fingerprint=",'''    identity["solver"]=hashlib.sha256((dst/'pose_pass.py').read_bytes()).hexdigest()
    save(target/'protocol.json',identity)
    if mode=='diagnostic':job['outputs'].append(str(target/'conditional.npz'))
    fingerprint=''').replace('        count,ape=score',"""        if mode=='diagnostic':shutil.copyfile(tmp/'conditional.npz',target/'conditional.npz')
        count,ape=score""")
 compile(s,'runner.py','exec')
 z.writestr('runner.py',s)
Path('launch_'+run+'.py').write_text(Path('../usage/launch_u1.py').read_text().replace("r/'u1'","r/'"+run+"'"))
