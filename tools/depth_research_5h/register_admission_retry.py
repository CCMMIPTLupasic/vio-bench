"""Record retries of jobs that never started GPU work while waiting for idle."""
import yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2]
jobs=[('metric_consensus','smoke'),('metric_consensus','full'),('point_budget','smoke'),('point_budget','full'),('mono_raw','full')]
for policy,mode in jobs:
 src=R/'kg/nodes/exp'/f'depth5h-m3ed-{policy.replace("_","-")}-{mode}-20261204.md'
 _,head,body=src.read_text().split('---',2);s=yaml.safe_load(head)
 parent='exp/'+src.stem;s.update(status='planned',parent=parent);s.pop('metrics',None)
 s['config']['resource_admission']='Our GPU jobs remain serial; allow foreign load with>=3072MiB free. Report contended wall/latency, true own/deviceNVML separately. No foreign processes modified.'
 s['raw']=[dict(kind='admission',uri='proj://results/depth-research-5h-20261204/resource-admission.json')]
 dest=src.with_name(f'depth5h-m3ed-{policy.replace("_","-")}-shared-{mode}-20261204.md');assert not dest.exists()
 text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---\nSame numeric method and immutable input caches; earlier job was interrupted before any GPU odometry child started, solely to change admission policy.\n';assert len(text.encode())<=3000,(dest,len(text.encode()));dest.write_text(text)
print('Registered5 admission retries')
