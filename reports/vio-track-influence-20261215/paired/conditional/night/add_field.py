from pathlib import Path
import zipfile
def add(s):
 s=s.replace('    assert mode in PEER','    assert mode in PEER+FIELD')
 s=s.replace('factor=peer_weights(other,q,ids,inv,mode)',"""if mode in FIELD:
                factor=(q>=.85).to(q.dtype) if mode.endswith('gate') else q
            else:factor=peer_weights(other,q,ids,inv,mode)""")
 s=s.replace('    main.select,other.select=select_main,select_other','    main.select,other.select=select_main,select_other\n    if mode in FIELD:attach_shift(other,mode)')
 return s+'\n'+Path('common_shift.py').read_text()
if __name__=='__main__':
 with zipfile.ZipFile('n2.zip') as z:
  Path('model.py').write_text(add(z.read('hook.py').decode()))
