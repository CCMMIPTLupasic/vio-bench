"""Construct matched M3ED camera calibration and gyro noise controls."""
from pathlib import Path
import json,zipfile
from restart import RESTART,build
CAL={f'n{36+i}':v for i,v in enumerate(RESTART.values())}
EXTRA={'n32':'sandCal','n33':'pondsCal','n42':'sandNoise','n43':'pondsNoise'}
def make(batch,source,correct,gyro=False,short=False):
 with zipfile.ZipFile(source+'.zip') as src:files={k:src.read(k) for k in src.namelist()}
 hook=files['hook.py'].decode()
 if batch in EXTRA:
  with zipfile.ZipFile('n26.zip') as f:hook=f.read('hook.py').decode()
  ds=json.loads(files['jobs.json'])[0][0]
  files['jobs.json']=json.dumps([[ds,m] for m in (['balanced','singleGuard'] if short else ['balanced','singleNormalized','singleGuard','dualGuard'])]).encode()
 if correct:
  hook=hook.replace('def install(mode):','def install(mode):\n    apply_camera_offset()')+'\n'+Path('camera_offset.py').read_text()
  assert '    apply_camera_offset()' in hook
  x=files['runner.py'].decode().replace("        assert 'INSTALLED '","        assert 'APPLY_M3ED_OFFSET_1.5' in log.read_text()\n        assert 'INSTALLED '")
  assert 'APPLY_M3ED_OFFSET_1.5' in x
  files['runner.py']=x.encode()
 if gyro:
  x=files['runner.py'].decode().replace("    cmd=load(old/'command.json')","""    noise=load(Path(c['config']))
    noise.update(gyro_density=.0005582200197104222,gyro_bias_sigma=.00013011240032788943,rotation_floor_rad=0.)
    c['config']=str(target/'test_gyro.json')
    save(Path(c['config']),noise)
    spec=dict(spec,gyro_control=noise)
    cmd=load(old/'command.json')""")
  assert 'gyro_control' in x
  files['runner.py']=x.encode()
 files['hook.py']=hook.encode()
 with zipfile.ZipFile(batch+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for name,content in files.items():
   if name.endswith('.py'):compile(content,name,'exec')
   z.writestr(name,content)
 Path('launch_'+batch+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))
if __name__=='__main__':
 make('n32','n14',True);make('n33','n23',True)
 build('n34',0);make('n35','n34',True)
 for j in range(6):make('n'+str(36+j),'n'+str(26+j),True)
 make('n42','n14',True,True,True);make('n43','n23',True,True,True)
