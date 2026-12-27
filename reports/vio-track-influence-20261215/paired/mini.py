from pathlib import Path
import time,subprocess
r=Path.home()/'vb/twig-ablation-20261215'
print('time',time.time(),'left',int(float((r/'deadline').read_text())-time.time()))
print((r/'right.log').read_text()[-250:])
print([(p.name,len(list(p.glob('**/*.png')))) for p in Path('/dev/shm').glob('vb-fomo-right-*')])
for d in sorted(r.glob('r*/runner.log')):
 print(d.parent.name,d.read_text()[-650:])
 logs=sorted(d.parent.glob('*/log'),key=lambda f:f.stat().st_mtime)
 if logs: print(logs[-1].parent.name,logs[-1].read_text()[-900:])
