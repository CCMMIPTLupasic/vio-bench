from pathlib import Path
import zipfile,sys,json,subprocess
def add(s):
 s=s.replace('    assert mode in PEER','    if mode.startswith("single"):return single(mode)\n    assert mode in DENSE+PEER')
 s=s.replace('factor=peer_weights(other,q,ids,inv,mode)','factor=value(other,mode,q) if mode in DENSE else peer_weights(other,q,ids,inv,mode)')
 return s+'\n'+Path('density.py').read_text()+'\n'+Path('common_shift.py').read_text()
def single_runner(batch):
 z=Path(batch+'.zip')
 with zipfile.ZipFile(z) as f:m={k:f.read(k) for k in f.namelist()}
 s=m['runner.py'].decode().replace("for f in ('groups.txt','pooled.txt')","for f in (() if mode.startswith('single') else ('groups.txt','pooled.txt'))").replace("for file in ('groups.txt','pooled.txt')","for file in (() if mode.startswith('single') else ('groups.txt','pooled.txt'))")
 m['runner.py']=s.encode()
 compile(s,'runner.py','exec')
 with zipfile.ZipFile(z,'w',zipfile.ZIP_DEFLATED) as f:
  for k,v in m.items():f.writestr(k,v)
if __name__=='__main__':
 with zipfile.ZipFile('n2.zip') as z:
  Path('model.py').write_text(add(z.read('hook.py').decode()))
 subprocess.run([sys.executable,'bundle.py',*sys.argv[1:]],check=True)
 single_runner(sys.argv[1])
