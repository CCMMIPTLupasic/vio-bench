from pathlib import Path
import zipfile
def add(s):
 s=s.replace('    assert mode in PEER','    assert mode in PEER+RAY')
 s=s.replace('factor=peer_weights(other,q,ids,inv,mode)','factor=(ray_weights if mode in RAY else peer_weights)(other,q,ids,inv,mode)')
 return s+'\n'+Path('rays.py').read_text()+'\n'+Path('ray_model.py').read_text()
if __name__=='__main__':
 with zipfile.ZipFile('n2.zip') as z:
  Path('model.py').write_text(add(z.read('hook.py').decode()))
