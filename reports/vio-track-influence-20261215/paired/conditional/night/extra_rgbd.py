from pathlib import Path
import zipfile
def extend(s,modes):
 with zipfile.ZipFile('n6.zip') as z:base=z.read('hook.py').decode()
 s=s.replace('    assert mode in PEER','    if mode.startswith("single"):return single(mode)\n    assert mode in RAY+PEER')
 s=s.replace('else:factor=peer_weights(other,q,ids,inv,mode)','else:factor=(ray_weights if mode in RAY else peer_weights)(other,q,ids,inv,mode)')
 s=s+'\n'+base[base.index('"""Conservative diagonal'):]
 with zipfile.ZipFile('n4.zip') as z:ray=z.read('hook.py').decode()
 return s+'\n'+ray[ray.index('"""GT-free consistency'):]
