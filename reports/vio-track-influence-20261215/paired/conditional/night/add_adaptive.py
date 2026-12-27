from pathlib import Path
import zipfile,sys,json
from reuse import clone
with zipfile.ZipFile('n10.zip') as f:
 s=f.read('hook.py').decode()
a=s.index('    select_a,select_b=main.select')
b=s.index('    main.summary[',a)
s=s[:a]+'''    main.select,other.select=gated_pair(main,other,mode)
'''+s[b:]
s=s.replace('    assert mode in DENSE+PEER','    assert mode in ADAPTIVE').replace('factor=value(model,mode,q)','factor=normalized(model,q,mode,enter(model,q,mode))')
s=s.replace('Rotation.from_quat(self.previous_a[4:])*Rotation.from_quat(self.previous_b[4:]).inv()','Rotation.from_quat(a[4:])*Rotation.from_quat(b[4:]).inv()')
s=s+'\n'+Path('adaptive.py').read_text()
assert 'gated_pair(' in s and 'Rotation.from_quat(a[4:])' in s
compile(s,'hook.py','exec')
Path('adapt_model.py').write_text(s)
def patch(batch,ds,methods,setup):
 with zipfile.ZipFile(setup+'.zip') as src,zipfile.ZipFile(batch+'.zip','w',zipfile.ZIP_DEFLATED) as z:
  for k in src.namelist():
   if k not in ('jobs.json','hook.py'):z.writestr(k,src.read(k))
  z.writestr('hook.py',s)
  z.writestr('jobs.json',json.dumps([[x,m] for m in methods for x in ds]))
 Path('launch_'+batch+'.py').write_text(Path('launch_n2.py').read_text().replace("r/'n2'","r/'"+batch+"'"))
if __name__=='__main__':
 dev=['m3ed','summer','winter','rosario','park','garden']
 patch('n16',dev,['singleGuard'],'n6')
 patch('n17',dev,['dualGuard'],'n6')
 patch('n18',['m3ed','park','winter'],['dualUnit','dualShuffle','singleRamp'],'n6')
 for i,ds in enumerate(['sand','grass2','grass1','rough'],19):
  patch('n'+str(i),[ds],['singleGuard','dualGuard'],'n14' if ds=='sand' else 'n11')
