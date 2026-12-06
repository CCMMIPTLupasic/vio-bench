"""New attempts keep the original failed smoke evidence intact."""
import yaml
from pathlib import Path
R=Path(__file__).resolve().parents[2]
for seed in (1,2):
 for family in ('all','mono_raw'):
  for mode in ('smoke','full'):
   old=R/'kg/nodes/exp'/f'depth2h-terrasentia-{family.replace("_","-")}-seed{seed}-{mode}-20261205.md'
   _,head,body=old.read_text().split('---',2);s=yaml.safe_load(head)
   s['status']='planned';s.pop('metrics',None)
   s['config']['seed']=f'Global0 and cache-manifest initial_depth_seed0 unchanged. Actual BA initial rho seed{seed} pinned independently in generatedentry; strict cache validation unchanged.'
   s['config']['correction']='Previous smoke failed because cache also fingerprints initial_depth_seed; new directory preserves that attempt and changes only numerical BA initializer after reading immutable cached data.'
   s['raw']=[dict(kind='source',uri='proj://tools/depth_research_2h/prepare_retry.py'),dict(kind='previous',uri=f'kg://exp/{old.stem}')]
   s['parent']=f'exp/{old.stem}';text='---\n'+yaml.safe_dump(s,allow_unicode=True,sort_keys=False)+'---\nTechnical retry; same preregistered numerical sensitivity, no source metadata rewritten.\n'
   dest=old.with_name(old.name.replace(f'-seed{seed}-',f'-seed{seed}-retry-'));assert not dest.exists();assert len(text.encode())<=3000,(len(text.encode()),dest)
   dest.write_text(text)
print('Registered eight corrected smoke/full attempts')
