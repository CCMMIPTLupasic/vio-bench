from pathlib import Path
import time, json
root=Path.home()/'vb/twig-ablation-20261215'
for _ in range(32):
 if (root/'u2/runner.log').read_text().endswith('finished\n'): break
 time.sleep(2)
for k in ('u1','u2'):
 jobs=[json.loads(x.read_text()) for x in (root/k).glob('*/state.json')]
 print(k,len(jobs),[x['status'] for x in jobs],sum(x.get('wall_s',0)for x in jobs))
 print('queue complete', (root/k/'runner.log').read_text().endswith('finished\n'))
 print('ClearML quota', 'metrics_storage' in (root/k/'runner.log').read_text())
print(int(float((root/'deadline').read_text())-time.time()),'s left under common deadline')
