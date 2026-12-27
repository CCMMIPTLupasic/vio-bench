from pathlib import Path
import time
r=Path.home()/'vb/twig-ablation-20261215'
print('time',time.time(),'left',int(float((r/'deadline').read_text())-time.time()) if (r/'deadline').exists() else '-')
print((r/'right.log').read_text()[-250:])
for d in sorted(r.glob('*/runner.log')):
 print(d.parent.name,d.read_text()[-750:])
 logs=sorted(d.parent.glob('*/log'),key=lambda f:f.stat().st_mtime)
 if logs: print(logs[-1].parent.name,logs[-1].read_text()[-640:])
