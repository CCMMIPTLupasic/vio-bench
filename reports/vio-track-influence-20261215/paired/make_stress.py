from pathlib import Path
import zipfile,json
r=Path(__file__).parent
config=json.loads((r/'stress_design.json').read_text())
jobs=[[case,mode+'_'+regime] for case in config['sequences'] for regime in config['interventions'] for mode in config['modes']]
with zipfile.ZipFile(r/'jobs.zip') as src,zipfile.ZipFile(r/'stress.zip','w',zipfile.ZIP_DEFLATED) as out:
 for f in src.namelist():
  body=src.read(f)
  if f=='jobs.json':body=json.dumps(jobs).encode()
  if f=='hook.py':
   s=body.decode().replace('    from tools.native_joint import sparse_frontend',"""    mode,regime=mode.split('_')
    from tools.native_joint import sparse_frontend""").replace('        original(slam)',"""        original(slam)
        from stress_hook import inject
        from pathlib import Path
        import os
        inject(slam,regime,Path(os.environ['ONLINE_TMP'])/'damage.json')""").replace("print('INSTALLED',mode,","print('INSTALLED',mode+'_'+regime,")
   compile(s,f,'exec')
   body=s.encode()
  if f=='runner.py':
   s=body.decode().replace("        count,ape=score(ds,p)","""        damage=load(tmp/'damage.json')
        assert damage['packets']>0 and damage['changed']>0
        save(target/'damage.json',damage)
        record['injection']=damage
        count,ape=score(ds,p)""")
   compile(s,f,'exec')
   body=s.encode()
  out.writestr(f,body)
 out.write(r/'stress_hook.py','stress_hook.py')
