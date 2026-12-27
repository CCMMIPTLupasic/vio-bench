from pathlib import Path
r=Path.home()/'vb'
for p in [r/'talk-live-v3/m3ed/late/late-entry.py',r/'balanced-20261213/balanced/tools/native_joint/prepare_online.py']:
 t=p.read_text()
 k=t.find('def init_motion(')
 print(k,t[k:k+2580])
